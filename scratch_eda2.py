import polars as pl

cat = pl.read_parquet("data/catalog.parquet")
req = pl.read_parquet("data/requests.parquet")

j = req.join(
    cat.rename({"microcat_id": "a_mc", "location_id": "a_loc", "region_id": "a_reg"}),
    left_on="anchor_item_id", right_on="item_id", how="left",
)

pool = j.select("request_id", "a_mc", "a_reg").join(
    cat.select("item_id", "microcat_id", "region_id"),
    left_on=["a_mc", "a_reg"], right_on=["microcat_id", "region_id"], how="inner",
)
stats = pool.group_by("request_id").len()
print(
    "pool size per request: mean=%.1f median=%d min=%d max=%d, requests with pool<=10: %d"
    % (stats["len"].mean(), stats["len"].median(), stats["len"].min(), stats["len"].max(),
       stats.filter(pl.col("len") <= 10).height)
)

h = pl.scan_parquet("data/history.parquet")
print("history unique users:", h.select(pl.col("user_id").n_unique()).collect().item())
n_hist_users = h.select("user_id").unique().collect()
print(
    "req users with history:",
    n_hist_users.join(req.select("user_id").unique(), on="user_id", how="semi").height,
    "/", req.select("user_id").n_unique(),
)

hx = h.join(
    req.select("user_id", "anchor_item_id", "anchor_view_offset_us").lazy(),
    left_on=["user_id", "item_id", "event_time_offset_us"],
    right_on=["user_id", "anchor_item_id", "anchor_view_offset_us"], how="semi",
).select(pl.len()).collect().item()
print("history rows matching (user,anchor,exact offset):", hx, "of", req.height)

tr = h.select(
    pl.col("event_time_offset_us").min().alias("mn"), pl.col("event_time_offset_us").max().alias("mx")
).collect()
print("event_time_offset_us min/max (days):", tr["mn"].item() / 86400e6, tr["mx"].item() / 86400e6)
print(
    "anchor_view_offset_us (days): min=%.1f max=%.1f"
    % (req["anchor_view_offset_us"].min() / 86400e6, req["anchor_view_offset_us"].max() / 86400e6)
)
