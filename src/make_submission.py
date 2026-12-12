"""
Стадия 5: итоговые answer.csv (requests) и answer_extra.csv (requests_extra).

Пайплайн инференса батчами (память не раздуваем):
1. один раз строим artifacts/user_ftm.parquet — (user_id, item_id) всех first_text_message
   (стриминг, 2 колонки);
2. батчами по request_id: читаем фичи из features.parquet, предсказываем CatBoost,
   исключаем пары (user, item) из user_ftm, сортируем по score, берём топ-10;
3. склеиваем части и пишем два CSV: request_id,item_ids (до 10 id через пробел).

Фильтры каталога (активность, та же microcat+region, не anchor) уже применены
на стадии кандидатогенерации.

Запуск:
  python -m src.make_submission
  python -m src.make_submission --limit 5000   # смоук
"""
import argparse
from pathlib import Path

import polars as pl
from catboost import CatBoostRanker

from .config import (
    ARTIFACTS_DIR,
    FEATURES,
    HISTORY,
    RANKER_MODEL,
    REQUESTS,
    REQUESTS_EXTRA,
    SUBMISSIONS_DIR,
    TOP_K,
    USER_FTM,
)
from .features import load_requests

BATCH_SIZE = 25_000

# фичи модели (без request_id/item_id)
MODEL_COLS = [
    "cov_score", "cov_session", "cov_day", "rank",
    "pop_at_anchor", "n_events_at_anchor",
    "user_viewed", "user_faved", "same_location",
]


def prepare_user_ftm() -> None:
    """(user_id, item_id) всех first_text_message — один стриминговый проход, 2 колонки."""
    if USER_FTM.exists():
        print(f"user_ftm уже есть: {USER_FTM}", flush=True)
        return
    print("prepare user_ftm...", flush=True)
    (
        pl.scan_parquet(HISTORY)
        .select(["user_id", "item_id", "event_type"])
        .filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"])
        .sink_parquet(str(USER_FTM))
    )
    n = pl.scan_parquet(str(USER_FTM)).select(pl.len()).collect().item()
    print(f"user_ftm: {n:,} rows -> {USER_FTM}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="смоук: первые N запросов")
    ap.add_argument("--main-only", action="store_true", help="только requests.parquet (31K, answer.csv)")
    args = ap.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)

    requests = pl.read_parquet(REQUESTS).sort("request_id") if args.main_only else load_requests()
    if args.limit:
        requests = requests.head(args.limit)
    req_ids = requests["request_id"].to_list()
    n = len(req_ids)
    print(f"requests total: {n:,}", flush=True)

    prepare_user_ftm()
    model = CatBoostRanker()
    model.load_model(str(RANKER_MODEL))
    print(f"model loaded: {RANKER_MODEL}", flush=True)

    parts_dir = ARTIFACTS_DIR / "submission_parts"
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    req_info = requests.select(["request_id", "user_id"])
    ftm = pl.scan_parquet(str(USER_FTM))
    feats = pl.scan_parquet(str(FEATURES))

    n_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    for b in range(n_batches):
        i = b * BATCH_SIZE
        batch_req = req_ids[i:i + BATCH_SIZE]
        df = (
            feats.filter(pl.col("request_id").is_in(batch_req))
            .collect()
            .join(req_info, on="request_id", how="left")
        )
        if df.height == 0:
            print(f"batch {b + 1}/{n_batches}: нет фичей, пропускаем", flush=True)
            continue
        df = df.with_columns(pl.lit(model.predict(df.select(MODEL_COLS).to_pandas())).alias("score"))
        # исключаем то, по чему юзер уже писал
        df = df.join(ftm.collect(), on=["user_id", "item_id"], how="anti")
        top = (
            df.sort(["request_id", "score"], descending=[False, True])
            .group_by("request_id", maintain_order=True)
            .agg(pl.col("item_id").head(TOP_K).alias("item_ids"))
        )
        top.write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}/{n_batches}: {top.height:,} requests", flush=True)

    all_preds = pl.scan_parquet(str(parts_dir / "*.parquet"))

    req_main = set(pl.read_parquet(REQUESTS)["request_id"].to_list())
    outputs = [
        (SUBMISSIONS_DIR / "answer.csv", pl.col("request_id").is_in(list(req_main))),
        (SUBMISSIONS_DIR / "answer_extra.csv", pl.col("request_id").is_in(req_ids)),
    ]
    for path, mask in outputs:
        out = (
            all_preds.filter(mask)
            .select([
                "request_id",
                pl.col("item_ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"),
            ])
            .collect()
            .sort("request_id")
        )
        out.write_csv(str(path))
        print(f"saved {out.height:,} rows -> {path}", flush=True)


if __name__ == "__main__":
    main()
