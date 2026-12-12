"""
Стадия 3: фичи для ранжирования пары (request, candidate).

Анти-ликаж: все фичи считаются строго ДО anchor_view_offset_us.
offset отрицательный: событие РАНЬШЕ anchor <=> event_time_offset_us БОЛЬШЕ anchor_view_offset_us.

Фичи:
- cov_score, cov_session, cov_day, rank, source — из candidates.parquet
- pop_at_anchor, n_events_at_anchor — популярность кандидата на момент anchor
  (item_time_stats.parquet: почасовые бакеты + кумулятивная сумма)
- user_viewed, user_faved — взаимодействовал ли юзер с кандидатом до anchor
- same_location — совпадение location_id anchor и кандидата

Память: вся история НЕ грузится. Один раз строим урезанные артефакты на диске:
- hist_req.parquet — история только юзеров из запросов, 4 колонки
- item_time_stats.parquet — (item_id, hour_bucket) -> cum stats
Дальше — батчи по request_id, каждый пишется в features_parts/.

Запуск:
  python -m src.features                      # все батчи + склейка в features.parquet
  python -m src.features --limit 2000         # смоук: первые 2000 запросов
  python -m src.features --start 10 --end 12  # только батчи 10..11 (нумерация с 0)
"""
import argparse
from pathlib import Path

import polars as pl

from .config import (
    ARTIFACTS_DIR,
    CANDIDATES,
    CATALOG,
    EVENT_WEIGHTS,
    FEATURES,
    HIST_REQ,
    HISTORY,
    ITEM_TIME_STATS,
    REQUESTS,
    REQUESTS_EXTRA,
)

BATCH_SIZE = 10_000
HOUR_US = 3_600_000_000  # 1 час в мкс

FEATURE_COLS = [
    "request_id", "item_id",
    "cov_score", "cov_session", "cov_day", "rank", "source",
    "pop_at_anchor", "n_events_at_anchor",
    "user_viewed", "user_faved", "same_location",
]


def load_requests() -> pl.DataFrame:
    return pl.concat([
        pl.read_parquet(REQUESTS),
        pl.read_parquet(REQUESTS_EXTRA),
    ]).unique(subset=["request_id"]).sort("request_id")


def prepare_hist_req(request_users: pl.Series, path: Path = HIST_REQ) -> Path:
    """Один стриминговый проход: история только юзеров из запросов, только нужные колонки."""
    if path.exists():
        print(f"hist_req уже есть: {path}", flush=True)
        return path
    print(f"prepare hist_req (история юзеров запросов, 4 колонки) -> {path} ...", flush=True)
    (
        pl.scan_parquet(HISTORY)
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .filter(pl.col("user_id").is_in(request_users))
        .sink_parquet(str(path))
    )
    n = pl.scan_parquet(str(path)).select(pl.len()).collect().item()
    print(f"hist_req: {n:,} rows -> {path}", flush=True)
    return path


def build_item_time_stats() -> None:
    """(item_id, hour_bucket) -> вес и число событий; затем кумулятивно по item. Стриминг на диск."""
    if ITEM_TIME_STATS.exists():
        print(f"item_time_stats уже есть: {ITEM_TIME_STATS}", flush=True)
        return
    print("item_time_stats (бакеты по часу)...", flush=True)
    (
        pl.scan_parquet(HISTORY)
        .select(["item_id", "event_type", "event_time_offset_us"])
        .with_columns(
            pl.col("event_type")
            .replace_strict(EVENT_WEIGHTS, default=0.0)
            .cast(pl.Float64)
            .alias("w")
        )
        .with_columns((pl.col("event_time_offset_us") // HOUR_US).cast(pl.Int32).alias("bucket"))
        .group_by(["item_id", "bucket"])
        .agg(pl.col("w").sum().cast(pl.Float32).alias("w_sum"), pl.len().cast(pl.UInt32).alias("n"))
        .sort(["item_id", "bucket"])
        .with_columns(
            pl.col("w_sum").cum_sum().over("item_id").alias("pop_cum"),
            pl.col("n").cum_sum().over("item_id").alias("n_cum"),
        )
        .select(["item_id", "bucket", "pop_cum", "n_cum"])
        .sink_parquet(str(ITEM_TIME_STATS))
    )
    n = pl.scan_parquet(str(ITEM_TIME_STATS)).select(pl.len()).collect().item()
    print(f"item_time_stats: {n:,} (item,bucket) rows -> {ITEM_TIME_STATS}", flush=True)


def build_features_for_batch(
    cand_batch: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    hist_req_path: Path,
) -> pl.DataFrame:
    req = requests.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"])
    cb = cand_batch.join(req, on="request_id", how="left")

    # --- фичи по каталогу (только location_id) ---
    cat = catalog.select(["item_id", "location_id"])
    cb = cb.join(cat.rename({"location_id": "cand_location"}), on="item_id", how="left")
    cb = cb.join(
        cat.rename({"item_id": "anchor_item_id", "location_id": "anchor_location"}),
        on="anchor_item_id", how="left",
    )
    cb = cb.with_columns((pl.col("cand_location") == pl.col("anchor_location")).cast(pl.Int8).alias("same_location"))

    # --- популярность кандидата на момент anchor (скан item_time_stats с диска) ---
    cb = cb.with_columns((pl.col("anchor_view_offset_us") // HOUR_US).cast(pl.Int32).alias("anchor_bucket"))
    batch_items = cb["item_id"].unique()
    stats_b = (
        pl.scan_parquet(str(ITEM_TIME_STATS))
        .filter(pl.col("item_id").is_in(batch_items))
        .collect()
    )
    pop = (
        cb.select(["request_id", "item_id", "anchor_bucket"])
        .join(stats_b, on="item_id", how="inner")
        .filter(pl.col("bucket") <= pl.col("anchor_bucket"))
        .group_by(["request_id", "item_id"])
        .agg(pl.col("pop_cum").max().alias("pop_at_anchor"),
             pl.col("n_cum").max().alias("n_events_at_anchor"))
    )
    cb = cb.join(pop, on=["request_id", "item_id"], how="left")
    cb = cb.with_columns([
        pl.col("pop_at_anchor").fill_null(0.0),
        pl.col("n_events_at_anchor").fill_null(0),
    ])

    # --- взаимодействие юзера с кандидатом до anchor (скан hist_req с диска) ---
    pairs = cb.select(["request_id", "user_id", "item_id", "anchor_view_offset_us"]).unique()
    batch_users = cb["user_id"].unique()
    uh = (
        pl.scan_parquet(str(hist_req_path))
        .filter(pl.col("user_id").is_in(batch_users))
        .join(pairs.lazy(), on=["user_id", "item_id"], how="inner")
        .filter(pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us"))
        .group_by(["request_id", "item_id"])
        .agg(
            (pl.col("event_type") == "view").any().alias("user_viewed"),
            (pl.col("event_type") == "favorite").any().alias("user_faved"),
        )
        .collect()
    )
    cb = cb.join(uh, on=["request_id", "item_id"], how="left")
    cb = cb.with_columns([
        pl.col("user_viewed").fill_null(False).cast(pl.Int8),
        pl.col("user_faved").fill_null(False).cast(pl.Int8),
    ])

    return cb.select(FEATURE_COLS).with_columns([
        pl.col("cov_score").fill_null(0.0),
        pl.col("cov_session").fill_null(0.0),
        pl.col("cov_day").fill_null(0.0),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="обработать только первые N запросов (смоук)")
    ap.add_argument("--main-only", action="store_true", help="только requests.parquet (31K, для Stepik)")
    ap.add_argument("--start", type=int, default=0, help="начальный номер батча (с 0)")
    ap.add_argument("--end", type=int, default=-1, help="конечный номер батча (не включительно, -1 = все)")
    ap.add_argument("--merge-only", action="store_true", help="только склеить features_parts в features.parquet")
    args = ap.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    requests = pl.read_parquet(REQUESTS).sort("request_id") if args.main_only else load_requests()
    if args.limit:
        requests = requests.head(args.limit)
    catalog = pl.read_parquet(CATALOG, columns=["item_id", "location_id"])

    if not args.merge_only:
        # в смоук-режиме hist_req зависит от подмножества запросов — кладём рядом, не затирая основной
        hist_path = HIST_REQ if not args.limit else ARTIFACTS_DIR / "hist_req_smoke.parquet"
        hist_path = prepare_hist_req(requests["user_id"].unique(), hist_path)
        build_item_time_stats()

    parts_dir = ARTIFACTS_DIR / "features_parts"
    parts_dir.mkdir(exist_ok=True)
    if args.start == 0:
        for f in parts_dir.glob("*.parquet"):
            f.unlink()

    req_ids = requests["request_id"].to_list()
    n = len(req_ids)
    n_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    end = n_batches if args.end < 0 else min(args.end, n_batches)

    if args.merge_only:
        pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(str(FEATURES))
        print(f"merged -> {FEATURES}", flush=True)
        return

    cand = pl.scan_parquet(str(CANDIDATES))
    for b in range(args.start, end):
        i = b * BATCH_SIZE
        batch_req = req_ids[i:i + BATCH_SIZE]
        cb = cand.filter(pl.col("request_id").is_in(batch_req)).collect()
        feats = build_features_for_batch(cb, requests, catalog, hist_path)
        feats.write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}/{n_batches}: {feats.height:,} pairs -> part-{b:04d}.parquet", flush=True)

    if end == n_batches and not args.limit:
        pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(str(FEATURES))
        print(f"saved features -> {FEATURES}", flush=True)
    elif args.limit:
        print(f"smoke mode: части в {parts_dir}, основной {FEATURES} не перезаписан", flush=True)


if __name__ == "__main__":
    main()
