import polars as pl
from src.config import HISTORY, REQUESTS
from src.validation import load_targets

requests = pl.read_parquet(REQUESTS)
targets = load_targets(requests)

req = requests.select(["request_id", "user_id", "anchor_view_offset_us"])
j = (
    req.lazy()
    .join(pl.scan_parquet(HISTORY).select(["user_id", "item_id", "event_time_offset_us"]), on="user_id")
    .filter(pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us"))
    .select(["request_id", "item_id"]).unique().collect()
)
print("user-history pairs до anchor:", j.height)

t_ex = targets.explode("target_items").rename({"target_items": "t_item"})
nonhit = t_ex.join(j, left_on=["request_id", "t_item"], right_on=["request_id", "item_id"], how="anti")
n_total = t_ex.height
n_hit = n_total - nonhit.height
print("recall user-history channel =", round(n_hit / n_total, 4))
full = nonhit.group_by("request_id").len()
covered = targets.height - full.height
print("запросов, где канал покрывает все таргеты:", covered, "из", targets.height)
