"""Полное обучение ранкера отдельным файлом (облегчённо): python train_full.py
Читает лимиты из config.yaml. По умолчанию 100K псевдо-запросов, 200 итераций."""
import yaml
from pathlib import Path
import polars as pl

CFG = yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
import pipeline as P


def main():
    pseudo = P.build_pseudo()
    pc, pf = P.ART / "pseudo_candidates.parquet", P.ART / "pseudo_features.parquet"
    if not pc.exists():
        P.stage_candidates(pseudo, out=pc)
    if not pf.exists():
        P.stage_features(pseudo, pc, pf)
    limit = CFG["max_train_requests"]
    if pseudo.height > limit:
        pseudo = pseudo.sample(limit, seed=CFG["seed"])
        print(f"subsample: {pseudo.height:,}", flush=True)
    from catboost import CatBoostRanker, Pool
    feats = (pl.scan_parquet(str(pf))
             .filter(pl.col("request_id").is_in(pseudo["request_id"].to_list()))
             .with_columns(pl.col("request_id").cast(pl.String),
                           pl.col("item_id").cast(pl.Int64))
             .collect())
    tgt = P.load_targets(pseudo)  # бинарный ftm-таргет
    tx = (tgt.with_columns(pl.col("request_id").cast(pl.String)).explode("target_items")
          .select("request_id", pl.col("target_items").cast(pl.Int64).alias("item_id"))
          .with_columns(pl.lit(1).alias("label")).unique(subset=["request_id", "item_id"]))
    print("feats dtypes:", feats.schema, flush=True)
    print("tx dtypes:", tx.schema, "tx rows:", tx.height, flush=True)
    print("sample feats:", feats.select(["request_id", "item_id"]).head(3).rows(),
          "sample tx:", tx.select(["request_id", "item_id"]).head(3).rows(), flush=True)
    n_pair = (feats.select(["request_id", "item_id"]).unique()
              .join(tx.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="inner").height)
    print(f"пересечение пар (request_id,item_id): {n_pair:,} из {tx.height:,}", flush=True)
    feats = feats.join(tx, on=["request_id", "item_id"], how="left") \
                 .with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    print(f"positives: {feats['label'].sum():,} / {feats.height:,}", flush=True)
    ordered = pseudo.sort("anchor_view_offset_us", descending=False)["request_id"].to_list()
    val_ids = set(ordered[:int(len(ordered) * CFG["val_frac"])])
    isv = feats["request_id"].is_in(list(val_ids))
    tr, va = feats.filter(~isv), feats.filter(isv)
    print(f"train {tr.height:,} / val {va.height:,}", flush=True)
    c = CFG["catboost"]
    model = CatBoostRanker(iterations=min(c["iterations"], 200), learning_rate=c["learning_rate"],
                           depth=c["depth"], loss_function=c["loss"], eval_metric="NDCG:top=10",
                           random_seed=CFG["seed"], verbose=25,
                           early_stopping_rounds=c["early_stopping_rounds"])
    model.fit(Pool(tr.select(P.FEATURE_COLS).to_pandas(), tr["label"].to_numpy(),
                   group_id=tr["request_id"].to_numpy(), cat_features=["source"]),
              eval_set=Pool(va.select(P.FEATURE_COLS).to_pandas(), va["label"].to_numpy(),
                            group_id=va["request_id"].to_numpy(), cat_features=["source"]))
    va = va.with_columns(pl.lit(model.predict(va.select(P.FEATURE_COLS).to_pandas())).alias("score"))
    preds = (va.sort(["request_id", "score"], descending=[False, True])
             .group_by("request_id", maintain_order=True).agg(pl.col("item_id").alias("item_ids")))
    print(f"NDCG@10 val (бинарный таргет): {P.evaluate(preds, P.load_targets(pseudo), k=10):.4f}", flush=True)
    model.save_model(str(P.ART / "ranker.cbm"))
    print(f"model -> {P.ART / 'ranker.cbm'}", flush=True)


if __name__ == "__main__":
    main()
