"""Жёстко вычищает из answer-файла anchor и past-ftm построчно. Запуск после stage_submit:
   python fix_answer.py ../submissions/answer.csv"""
import sys
from pathlib import Path

import polars as pl
import yaml

CFG = yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
D = Path(CFG["data_dir"])

path = sys.argv[1] if len(sys.argv) > 1 else str(Path(CFG["submissions_dir"]) / "answer.csv")
ans = pl.read_csv(path)
req = pl.read_parquet(str(D / "requests.parquet")).select(["request_id", "user_id", "anchor_item_id"])
ftm = (pl.scan_parquet(str(D / "history.parquet"))
       .select(["user_id", "item_id", "event_type"])
       .filter(pl.col("event_type") == "first_text_message")
       .select(["user_id", "item_id"]).collect().unique())

out = (ans.join(req, on="request_id", how="left")
       .with_columns(pl.col("item_ids").str.split(" ").alias("ids"))
       .with_columns(pl.col("ids").list.eval(
           pl.element().cast(pl.Int64).filter(
               (pl.element().cast(pl.Int64) != pl.col("anchor_item_id"))))
           .alias("ids"))
       .explode("ids")
       .join(ftm, left_on=["user_id", "ids"], right_on=["user_id", "item_id"], how="anti")
       .group_by("request_id", maintain_order=True)
       .agg(pl.col("ids").cast(pl.String).alias("item_ids"))
       .with_columns(pl.col("item_ids").list.join(" ").alias("item_ids"))
       .select(["request_id", "item_ids"]).sort("request_id"))
out.write_csv(path)
print(f"fixed {path}: rows={out.height}")
