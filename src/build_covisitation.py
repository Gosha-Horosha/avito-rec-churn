"""
Стадия 1: co-visitation матрица (i2i похожести) по history.parquet.

Строим ДВЕ матрицы с разным временным окном пар событий одного пользователя:
- "session": разрыв между событиями <= 30 минут — "выбирает прямо сейчас"
- "day":     разрыв <= 24 часов         — устойчивый интерес за сутки

Как строим:
1. История сортируется по (user_id, время) и ограничивается активными айтемами каталога.
2. Для каждой пары событий (i, i+k), k=1..PAIR_SKIP внутри одного юзера берём пару айтемов.
   Вес пары = max(вес события a, вес события b): сильный сигнал (favorite/ftm) важнее просмотра.
3. Нормировка на популярность кандидата: вес пары делим на log(1 + pop(item_b)),
   чтобы популярные айтемы не забивали матрицу.
4. Cosine-нормировка: score(a,b) = w(a,b) / sqrt(pop(a) * pop(b)).
5. Для каждого айтема-anchor (из requests + requests_extra) сохраняем топ-TOPK_NEIGHBORS соседей
   в каждой матрице.

Выход:
- artifacts/covisitation.parquet: item_id, neighbor_id, score, window
- artifacts/item_popularity.parquet: item_id, pop

Замечание по валидации: матрица строится по всей истории (стандартная практика для i2i),
но персональные фичи (was_viewed, популярность на момент запроса) считаются строго до anchor.
"""
import polars as pl

from .config import (
    ARTIFACTS_DIR,
    CATALOG,
    COVISITATION_WINDOW,
    DAY_US,
    EVENT_WEIGHTS,
    HISTORY,
    ITEM_POPULARITY,
    PAIR_SKIP,
    PAIR_WINDOW_US,
    REQUESTS,
    REQUESTS_EXTRA,
    SESSION_GAP_US,
    TOPK_NEIGHBORS,
)

WINDOWS = {
    "session": SESSION_GAP_US,
    "day": PAIR_WINDOW_US,
}


def load_history() -> pl.DataFrame:
    """История только по активным айтемам каталога, с весом события."""
    catalog_ids = pl.read_parquet(CATALOG, columns=["item_id"])
    h = (
        pl.read_parquet(
            HISTORY,
            columns=["user_id", "item_id", "event_type", "event_time_offset_us"],
        )
        .join(catalog_ids, on="item_id", how="semi")
        .with_columns(
            pl.col("event_type")
            .replace_strict(EVENT_WEIGHTS, default=0.0)
            .cast(pl.Float32)
            .alias("w")
        )
    )
    # хронологический порядок внутри юзера: offset отрицательный,
    # самое раннее событие имеет НАИБОЛЬШИЙ offset -> сортируем offset по убыванию
    return h.sort(["user_id", "event_time_offset_us"], descending=[False, True])


def build_pairs(h: pl.DataFrame) -> pl.DataFrame:
    """Пары (item_a, item_b) для событий i и i+k одного пользователя, k=1..PAIR_SKIP."""
    shifts = []
    for k in range(1, PAIR_SKIP + 1):
        shifts += [
            pl.col("item_id").shift(-k).over("user_id").alias(f"item_b{k}"),
            # gap > 0: разрыв во времени до следующего события (в мкс)
            (pl.col("event_time_offset_us") - pl.col("event_time_offset_us").shift(-k).over("user_id")).alias(f"gap{k}"),
            pl.col("w").shift(-k).over("user_id").alias(f"wb{k}"),
        ]
    h = h.with_columns(shifts)
    parts = []
    for k in range(1, PAIR_SKIP + 1):
        parts.append(
            h.select(
                pl.col("item_id").alias("item_a"),
                pl.col(f"item_b{k}").alias("item_b"),
                pl.max_horizontal(pl.col("w"), pl.col(f"wb{k}")).alias("w"),
                pl.col(f"gap{k}").alias("gap"),
            ).filter(
                pl.col("item_b").is_not_null()
                & (pl.col("item_a") != pl.col("item_b"))
            )
        )
    return pl.concat(parts)


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    anchors = pl.concat(
        [
            pl.read_parquet(REQUESTS, columns=["anchor_item_id"]),
            pl.read_parquet(REQUESTS_EXTRA, columns=["anchor_item_id"]),
        ]
    ).unique()

    print("load history...")
    h = load_history()
    print(f"history (active items only): {h.height:,} rows")

    # популярность айтема = суммарный вес всех его событий
    pop = h.group_by("item_id").agg(pl.col("w").sum().alias("pop"))
    pop.write_parquet(ITEM_POPULARITY)
    print(f"popularity: {pop.height:,} items -> {ITEM_POPULARITY}")

    print("build pairs...")
    pairs = build_pairs(h).join(anchors, left_on="item_a", right_on="anchor_item_id", how="semi")
    print(f"pairs with anchor as item_a: {pairs.height:,}")

    # нормировка на популярность кандидата: w / log(1 + pop(item_b))
    pairs = pairs.join(pop.select(pl.col("item_id").alias("item_b"), "pop"), on="item_b", how="left")
    pairs = pairs.with_columns((pl.col("w") / (1 + pl.col("pop")).log()).alias("w_norm"))

    out_frames = []
    for name, gap_us in WINDOWS.items():
        print(f"matrix '{name}' (gap <= {gap_us / 1e6 / 3600:.1f}h)...")
        agg = (
            pairs.filter(pl.col("gap") <= gap_us)
            .group_by(["item_a", "item_b"])
            .agg(pl.col("w_norm").sum().alias("w_sum"))
            .join(pop.select(pl.col("item_id").alias("item_a"), pl.col("pop").alias("pop_a")), on="item_a", how="left")
            .join(pop.select(pl.col("item_id").alias("item_b"), pl.col("pop").alias("pop_b")), on="item_b", how="left")
            .with_columns(
                (pl.col("w_sum") / (pl.col("pop_a") * pl.col("pop_b")).sqrt()).alias("score")
            )
            .with_columns(
                pl.col("score").rank(method="ordinal", descending=True).over("item_a").alias("rk")
            )
            .filter(pl.col("rk") <= TOPK_NEIGHBORS)
            .select(
                pl.col("item_a").alias("item_id"),
                pl.col("item_b").alias("neighbor_id"),
                "score",
                pl.lit(name).alias("window"),
            )
        )
        print(f"  neighbors: {agg.height:,}")
        out_frames.append(agg)

    cov = pl.concat(out_frames)
    cov.write_parquet(COVISITATION_WINDOW)
    print(f"saved {cov.height:,} rows -> {COVISITATION_WINDOW}")


if __name__ == "__main__":
    main()
