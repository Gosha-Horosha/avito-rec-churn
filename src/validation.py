"""
Честная офлайн-валидация: таргеты и метрики.

Таргет запроса: айтемы, по которым пользователь отправил first_text_message
в первые 24 часа ПОСЛЕ anchor_view_offset_us (только для оценки, никогда как фича).
Валидный таргет для выдачи: та же microcat_id и region_id, что у anchor (по каталогу),
и не сам anchor.
"""
import polars as pl

from .config import CATALOG, DAY_US, HISTORY, TARGET_WINDOW_US


def load_targets(requests: pl.DataFrame) -> pl.DataFrame:
    """request_id -> список валидных таргет-айтемов (first_text_message в окне 24ч после anchor).

    История не грузится в память: сканируем лениво, сначала отсекаем first_text_message
    (1.7% строк), потом джойним к запросам.
    """
    ftm = (
        pl.scan_parquet(HISTORY)
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .filter(pl.col("event_type") == "first_text_message")
        .collect()
    )
    j = requests.join(ftm, on="user_id", how="left")
    # offset отрицательный: событие ПОЗЖЕ anchor <=> offset события МЕНЬШЕ offset anchor
    in_window = j.filter(
        (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
        & (pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us") <= TARGET_WINDOW_US)
    ).select("request_id", "anchor_item_id", "item_id", "anchor_view_offset_us")

    catalog = pl.read_parquet(CATALOG, columns=["item_id", "microcat_id", "region_id"])
    req_cat = (
        requests.join(catalog, left_on="anchor_item_id", right_on="item_id", how="left")
        .select("request_id", pl.col("microcat_id").alias("anchor_microcat"), pl.col("region_id").alias("anchor_region"))
    )
    tgt = (
        in_window.join(
            catalog.select([
                pl.col("item_id"),
                pl.col("microcat_id").alias("tgt_microcat"),
                pl.col("region_id").alias("tgt_region"),
            ]),
            left_on="item_id", right_on="item_id", how="left",
        )
        .join(req_cat, on="request_id")
        .filter(
            (pl.col("tgt_microcat") == pl.col("anchor_microcat"))
            & (pl.col("tgt_region") == pl.col("anchor_region"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .group_by("request_id")
        .agg(pl.col("item_id").unique().alias("target_items"))
    )
    return tgt


def ndcg_at_k(relevances: list[int], k: int = 10) -> float:
    """relevances — бинарные релевантности в порядке выдачи. DCG@k / IDCG@k."""
    import math

    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(predictions: pl.DataFrame, targets: pl.DataFrame, k: int = 10) -> dict:
    """
    predictions: request_id, item_ids (list, по убыванию релевантности).
    targets: request_id, target_items (list).
    NDCG@k считаем по запросам с хотя бы одним таргетом (иначе знаменатель 0).
    """
    tgt_map = dict(zip(targets["request_id"].to_list(), targets["target_items"].to_list()))
    scores, hits = [], 0
    for rid, items in zip(predictions["request_id"].to_list(), predictions["item_ids"].to_list()):
        t = set(tgt_map.get(rid, []))
        if not t:
            continue
        hits += 1
        scores.append(ndcg_at_k([1 if it in t else 0 for it in items], k))
    n = len(scores)
    return {"ndcg@%d" % k: sum(scores) / n if n else 0.0, "n_requests_with_target": n}


def recall_at_k(candidates: pl.LazyFrame | pl.DataFrame, targets: pl.DataFrame, k: int = 100) -> float:
    """Recall@k кандидатогенерации: доля валидных таргетов, попавших в топ-k кандидатов.

    candidates — candidates.parquet (есть колонка rank), принимаем и LazyFrame.
    """
    if isinstance(candidates, pl.DataFrame):
        candidates = candidates.lazy()
    cand = (
        candidates
        .filter(pl.col("rank") < k)
        .group_by("request_id")
        .agg(pl.col("item_id").alias("cand_items"))
        .collect()
    )
    j = cand.join(targets, on="request_id", how="inner")
    if j.height == 0:
        return 0.0
    hit = j.select(
        pl.col("target_items").list.set_intersection(pl.col("cand_items")).list.len().alias("n_hit"),
        pl.col("target_items").list.len().alias("n_tgt"),
    )
    return float(hit["n_hit"].sum() / hit["n_tgt"].sum())
