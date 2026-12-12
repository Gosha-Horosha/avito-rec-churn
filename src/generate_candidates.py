"""
Стадия 2: кандидаты для каждого запроса (requests + requests_extra).

Каналы (объединяем, дедуплицируем, ранжируем):
1. co-visitation: соседи anchor из artifacts/covisitation.parquet
   (две матрицы session/day; берём макс score и ранги по каждой)
2. fallback: топ-N популярных айтемов в сегменте anchor (microcat_id × region_id)

Фильтры (жёсткие, по каталогу):
- кандидат активен (есть в каталоге — cov уже по активным, популярное берём из каталога)
- тот же microcat_id и region_id, что у anchor
- не сам anchor

Фильтр по пользователю (first_text_message) НЕ здесь: по схеме он применяется
после ранжирования с запасом (топ-30 -> фильтр -> топ-10), см. make_submission.py.

Выход: artifacts/candidates.parquet — request_id, item_id, score, rank, source,
        plus per-window scores: cov_session, cov_day
"""
import polars as pl

from .config import (
    ARTIFACTS_DIR,
    CANDIDATES,
    CATALOG,
    COVISITATION_WINDOW,
    ITEM_POPULARITY,
    N_CANDIDATES,
    REQUESTS,
    REQUESTS_EXTRA,
)

# сколько популярных айтемов на сегмент держим для fallback
SEGMENT_POP_TOP = 200
# обрабатываем запросы пачками, чтобы не раздувать память джойнами
BATCH_SIZE = 25_000


def load_requests() -> pl.DataFrame:
    req = pl.read_parquet(REQUESTS)
    req_extra = pl.read_parquet(REQUESTS_EXTRA)
    return pl.concat([req, req_extra]).unique(subset=["request_id"])


def process_batch(
    req_seg_batch: pl.DataFrame,
    catalog: pl.DataFrame,
    cov_pw: pl.DataFrame,
    seg_pop: pl.DataFrame,
) -> pl.DataFrame:
    """Кандидаты для одной пачки запросов. Все тяжёлые джойны — внутри пачки."""
    # --- канал 1: co-visitation ---
    cand_cov = (
        req_seg_batch.join(cov_pw, left_on="anchor_item_id", right_on="item_id", how="inner")
        .rename({"neighbor_id": "item_id"})
        .join(
            catalog.select(["item_id", "microcat_id", "region_id"]),
            on="item_id", how="left",
        )
        .filter(
            (pl.col("microcat_id") == pl.col("seg_microcat"))
            & (pl.col("region_id") == pl.col("seg_region"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .select(["request_id", "item_id", "cov_score", "cov_session", "cov_day"])
        .with_columns(pl.lit("cov").alias("source"))
    )
    # cov ранжируем своим score и обрезаем до N_CANDIDATES
    cand_cov = (
        cand_cov
        .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True).over("request_id").alias("cov_rank"))
        .filter(pl.col("cov_rank") <= N_CANDIDATES)
    )
    cov_cnt = cand_cov.group_by("request_id").len().rename({"len": "n_cov"})

    # --- канал 2: популярное в сегменте (fallback) ---
    # добивает только те запросы, где cov дал меньше N_CANDIDATES
    cand_pop = (
        req_seg_batch.join(seg_pop, left_on=["seg_microcat", "seg_region"],
                           right_on=["microcat_id", "region_id"], how="left")
        .explode(["item_id", "pop"])
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select(["request_id", "item_id", pl.col("pop").cast(pl.Float64).alias("cov_score")])
        # выкидываем айтемы, уже попавшие через cov
        .join(cand_cov.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
        .join(cov_cnt, on="request_id", how="left")
        .with_columns(pl.col("n_cov").fill_null(0))
        .with_columns((pl.col("cov_score").rank(method="ordinal", descending=True).over("request_id") + pl.col("n_cov")).alias("rank"))
        .filter(pl.col("rank") <= N_CANDIDATES)
        .with_columns([pl.lit(0.0).alias("cov_session"), pl.lit(0.0).alias("cov_day"),
                       pl.lit("pop").alias("source")])
        .select(["request_id", "item_id", "cov_score", "cov_session", "cov_day", "rank", "source"])
    )
    cand_cov = cand_cov.select(["request_id", "item_id", "cov_score", "cov_session", "cov_day",
                               pl.col("cov_rank").alias("rank"), "source"])

    # --- объединяем: cov идёт первым по rank, pop добивает ---
    return (
        pl.concat([cand_cov, cand_pop], how="diagonal_relaxed")
        .sort(["request_id", "rank"])
    )


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    requests = load_requests()
    print(f"requests total: {requests.height:,}")

    catalog = pl.read_parquet(CATALOG)
    # сегмент anchor-а по каталогу
    req_seg = requests.join(
        catalog.select(["item_id", "microcat_id", "region_id"]),
        left_on="anchor_item_id",
        right_on="item_id",
        how="left",
    ).rename({"microcat_id": "seg_microcat", "region_id": "seg_region"}).select(
        ["request_id", "anchor_item_id", "anchor_view_offset_us", "seg_microcat", "seg_region"]
    )

    # --- канал 1: co-visitation (матрица соседей, общая для всех пачек) ---
    cov = pl.read_parquet(COVISITATION_WINDOW)
    cov_pw = cov.pivot(
        values="score", index=["item_id", "neighbor_id"], on="window",
        aggregate_function="first",
    ).rename({"session": "cov_session", "day": "cov_day"})
    for c in ("cov_session", "cov_day"):
        if c not in cov_pw.columns:
            cov_pw = cov_pw.with_columns(pl.lit(0.0).alias(c))
    cov_pw = cov_pw.with_columns(
        pl.max_horizontal("cov_session", "cov_day").alias("cov_score")
    )
    print(f"cov matrix: {cov_pw.height:,} neighbor pairs")

    # --- канал 2: топ популярных на сегмент (общий для всех пачек) ---
    pop = pl.read_parquet(ITEM_POPULARITY)
    seg_pop = (
        catalog.join(pop, on="item_id", how="inner")
        .sort("pop", descending=True)
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .agg(pl.col("item_id").head(SEGMENT_POP_TOP), pl.col("pop").head(SEGMENT_POP_TOP))
    )
    print(f"segment pop: {seg_pop.height:,} segments")

    # шардируем: каждая пачка пишется на диск, в памяти не накапливаем
    parts_dir = ARTIFACTS_DIR / "candidates_parts"
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    n = req_seg.height
    n_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, n, BATCH_SIZE):
        b = i // BATCH_SIZE
        batch = req_seg.slice(i, BATCH_SIZE)
        part = process_batch(batch, catalog, cov_pw, seg_pop)
        part.write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}/{n_batches}: done ({i + batch.height:,}/{n:,} requests)", flush=True)

    # стриминговая запись: не материализуем все шарды в памяти
    pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(str(CANDIDATES))
    import pyarrow.parquet as pq
    n_rows = pq.ParquetFile(CANDIDATES).metadata.num_rows
    cnt = pl.scan_parquet(str(CANDIDATES)).group_by("request_id").len().collect()
    print(f"saved candidates: {n_rows:,} rows, {cnt.height:,} requests -> {CANDIDATES}")
    print(f"кандидатов на запрос: медиана {cnt['len'].median()}, мин {cnt['len'].min()}, макс {cnt['len'].max()}")


if __name__ == "__main__":
    main()
