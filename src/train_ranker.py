"""
Стадия 4: обучение ранжера (CatBoost, rank objective) + честная офлайн-валидация.

Таргет (ТОЛЬКО для обучения/оценки, никогда как фича):
first_text_message в первые 24ч после anchor_view_offset_us, валидный по фильтрам выдачи.

Обучаемся только на requests.parquet (31K, те что проверяет Stepik) — features для них
~3M строк и влезают в память. Валидационный сплит — по request_id (80/20), чтобы
не было пересечения юзеров между train/val.

Метрика: NDCG@10 на val-части (validation.evaluate). Модель -> artifacts/ranker.cbm.

Запуск:
  python -m src.train_ranker
"""
import argparse

import polars as pl
from catboost import CatBoostRanker, Pool

from .config import ARTIFACTS_DIR, FEATURES, RANKER_MODEL, REQUESTS
from .validation import evaluate, load_targets

FEATURE_COLS = [
    "cov_score", "cov_session", "cov_day", "rank",
    "pop_at_anchor", "n_events_at_anchor",
    "user_viewed", "user_faved", "same_location",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="смоук: первые N запросов из requests")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    requests = pl.read_parquet(REQUESTS)
    if args.limit:
        requests = requests.head(args.limit)
    req_ids = requests["request_id"].to_list()
    print(f"requests for train/val: {len(req_ids):,}", flush=True)

    print("loading features for these requests...", flush=True)
    feats = (
        pl.scan_parquet(str(FEATURES))
        .filter(pl.col("request_id").is_in(req_ids))
        .collect()
    )
    print(f"features: {feats.height:,} pairs", flush=True)

    print("loading targets...", flush=True)
    targets = load_targets(requests)
    tgt_map = dict(zip(targets["request_id"].to_list(), targets["target_items"].to_list()))
    print(f"requests with >=1 valid target: {len(tgt_map):,}", flush=True)

    feats = feats.with_columns(
        pl.col("request_id")
        .map_elements(lambda rid: pl.Series(tgt_map.get(rid, [])), return_dtype=pl.List(pl.Int64))
        .alias("target_items")
    )
    feats = feats.with_columns(
        pl.col("item_id").is_in(pl.col("target_items")).cast(pl.Int8).alias("label")
    ).drop("target_items")
    print(f"positives: {feats['label'].sum():,} / {feats.height:,}", flush=True)

    # сплит по request_id
    import numpy as np
    rng = np.random.default_rng(42)
    uniq = np.array(req_ids)
    rng.shuffle(uniq)
    n_val = int(len(uniq) * args.val_frac)
    val_ids = set(uniq[:n_val].tolist())
    is_val = feats["request_id"].map_elements(lambda r: r in val_ids, return_dtype=pl.Boolean)
    train = feats.filter(~is_val)
    val = feats.filter(is_val)
    print(f"train: {train.height:,} pairs / {len(uniq) - n_val:,} req; val: {val.height:,} pairs / {n_val:,} req", flush=True)

    train_pool = Pool(
        data=train.select(FEATURE_COLS).to_pandas(),
        label=train["label"].to_numpy(),
        group_id=train["request_id"].to_numpy(),
    )
    val_pool = Pool(
        data=val.select(FEATURE_COLS).to_pandas(),
        label=val["label"].to_numpy(),
        group_id=val["request_id"].to_numpy(),
    )

    model = CatBoostRanker(
        iterations=500,
        learning_rate=0.1,
        depth=6,
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        random_seed=42,
        verbose=50,
        early_stopping_rounds=50,
    )
    print("training...", flush=True)
    model.fit(train_pool, eval_set=val_pool)

    # офлайн NDCG@10 на val
    val = val.with_columns(pl.lit(model.predict(val_pool)).alias("score"))
    preds = (
        val.sort(["request_id", "score"], descending=[False, True])
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").alias("item_ids"))
        .select(["request_id", "item_ids"])
    )
    res = evaluate(preds, targets, k=10)
    print(f"NDCG@10 (val) = {res['ndcg@10']:.4f}  (на {res['n_requests_with_target']} запросах с таргетом)", flush=True)

    model.save_model(str(RANKER_MODEL))
    print(f"model -> {RANKER_MODEL}", flush=True)


if __name__ == "__main__":
    main()
