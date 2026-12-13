"""
all_in_one.py — единый файл пайплайна Avito Bootcamp i2i (пока не разнесён по src/).

Стадии (CLI):
  python all_in_one.py eda            — аккуратный EDA датасета (формы, события, время, таргеты)
  python all_in_one.py diag           — диагностика Recall@100 кандидатогенерации
  python all_in_one.py covisitation   — co-visitation матрицы (session/day, симметричные, tau-decay)
  python all_in_one.py candidates     — кандидатогенерация (cov + popularity fallback, фильтры)
  python all_in_one.py features       — фичи ранкера (строго до anchor)
  python all_in_one.py train          — CatBoost ranker + NDCG@10 (random или time split)
  python all_in_one.py submit         — answer.csv / answer_extra.csv
  python all_in_one.py all            — covisitation -> candidates -> features -> train -> submit

Данные: public_dataset/{catalog,history,requests,requests_extra}.parquet
Артефакты: artifacts/, сабмиты: submissions/

Анти-ликаж: offset отрицательный (сбор = 0), чем МЕНЬШЕ offset, тем ПОЗЖЕ событие (проверено эмпирически, клетка 0.6).
Событие до anchor (раньше) <=> event_time_offset_us > anchor_view_offset_us.
Таргет (только для оценки/обучения): first_text_message в первые 24ч после anchor.
"""
import argparse
import math
from pathlib import Path

import polars as pl

# ============================== CONFIG ==============================

DATA_DIR = Path("public_dataset")
CATALOG = DATA_DIR / "catalog.parquet"
HISTORY = DATA_DIR / "history.parquet"
REQUESTS = DATA_DIR / "requests.parquet"
REQUESTS_EXTRA = DATA_DIR / "requests_extra.parquet"

ARTIFACTS_DIR = Path("artifacts")
COVISITATION = ARTIFACTS_DIR / "covisitation.parquet"
CANDIDATES = ARTIFACTS_DIR / "candidates.parquet"
FEATURES = ARTIFACTS_DIR / "features.parquet"
RANKER_MODEL = ARTIFACTS_DIR / "ranker.cbm"
ITEM_POPULARITY = ARTIFACTS_DIR / "item_popularity.parquet"
HIST_REQ = ARTIFACTS_DIR / "hist_req.parquet"
ITEM_TIME_STATS = ARTIFACTS_DIR / "item_time_stats.parquet"
USER_FTM = ARTIFACTS_DIR / "user_ftm.parquet"
USER_RECENT = ARTIFACTS_DIR / "user_recent.parquet"
PSEUDO_REQUESTS = ARTIFACTS_DIR / "pseudo_requests.parquet"
PSEUDO_CANDIDATES = ARTIFACTS_DIR / "pseudo_candidates.parquet"
PSEUDO_FEATURES = ARTIFACTS_DIR / "pseudo_features.parquet"
PSEUDO_HIST_REQ = ARTIFACTS_DIR / "pseudo_hist_req.parquet"

# персональные каналы: сколько последних айтемов юзера до anchor берём для 2-hop
USER_HIST_ITEMS = 20

SUBMISSIONS_DIR = Path("submissions")

EVENT_WEIGHTS = {"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}

N_CANDIDATES = 100
TOP_K = 10
SEGMENT_POP_TOP = 200

DAY_US = 24 * 3600 * 1_000_000
HOUR_US = 3_600_000_000
TARGET_WINDOW_US = DAY_US

# co-visitation: окно пары, tau затухания, сколько пар вперёд смотрим
WINDOWS = {
    "session": {"gap_us": 30 * 60 * 1_000_000, "tau_us": 10 * 60 * 1_000_000},
    "day": {"gap_us": DAY_US, "tau_us": 6 * 3600 * 1_000_000},
}
PAIR_SKIP = 2
TOPK_NEIGHBORS = 200
SYMMETRIC_PAIRS = True  # пары в обе стороны: (a,b) и (b,a)

FEATURE_COLS = [
    "cov_score", "cov_session", "cov_day", "rank", "source",
    "pop_at_anchor", "n_events_at_anchor",
    "user_viewed", "user_faved", "same_location",
]


# ============================== HELPERS ==============================

def load_requests(main_only: bool = False) -> pl.DataFrame:
    req = pl.read_parquet(REQUESTS)
    if main_only:
        return req.sort("request_id")
    extra = pl.read_parquet(REQUESTS_EXTRA)
    return pl.concat([req, extra]).unique(subset=["request_id"]).sort("request_id")


def load_targets(requests: pl.DataFrame, segment_filter: bool = True) -> pl.DataFrame:
    """request_id -> target_items: first_text_message в первые 24ч после anchor.

    segment_filter=True: таргет валиден для выдачи (та же microcat+region, не anchor).
    segment_filter=False: любой ftm после anchor (для диагностики цены фильтра).
    Только для оценки/обучения, никогда как фича.
    """
    ftm = (
        pl.scan_parquet(HISTORY)
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .filter(pl.col("event_type") == "first_text_message")
        .collect()
    )
    j = requests.join(ftm, on="user_id", how="left")
    in_window = j.filter(
        (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
        & (pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us") <= TARGET_WINDOW_US)
    ).select("request_id", "anchor_item_id", "item_id")

    if not segment_filter:
        return (
            in_window.filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .group_by("request_id")
            .agg(pl.col("item_id").unique().alias("target_items"))
        )

    catalog = pl.read_parquet(CATALOG, columns=["item_id", "microcat_id", "region_id"])
    req_cat = (
        requests.join(catalog, left_on="anchor_item_id", right_on="item_id", how="left")
        .select("request_id", pl.col("microcat_id").alias("anchor_microcat"),
                pl.col("region_id").alias("anchor_region"))
    )
    tgt = (
        in_window.join(
            catalog.select([
                "item_id",
                pl.col("microcat_id").alias("tgt_microcat"),
                pl.col("region_id").alias("tgt_region"),
            ]),
            on="item_id", how="left",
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
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(predictions: pl.DataFrame, targets: pl.DataFrame, k: int = 10,
             only_with_target: bool = True) -> dict:
    """NDCG@k по выдаче. only_with_target=False: запросы без таргета дают 0
    (так считает грейдер — полезно для корреляции локальной метрики с лидербордом)."""
    tgt_map = dict(zip(targets["request_id"].to_list(), targets["target_items"].to_list()))
    scores = []
    for rid, items in zip(predictions["request_id"].to_list(), predictions["item_ids"].to_list()):
        t = set(tgt_map.get(rid, []))
        if only_with_target and not t:
            continue
        scores.append(ndcg_at_k([1 if it in t else 0 for it in items], k))
    n = len(scores)
    return {"ndcg@%d" % k: sum(scores) / n if n else 0.0, "n_scored": n}


def recall_at_k(candidates: pl.LazyFrame | pl.DataFrame, targets: pl.DataFrame, k: int = 100) -> float:
    """Глобальный Recall@k: доля таргетов, попавших в топ-k кандидатов."""
    if isinstance(candidates, pl.DataFrame):
        candidates = candidates.lazy()
    cand = (
        candidates.filter(pl.col("rank") <= k)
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


def recall_per_request(candidates: pl.DataFrame, targets: pl.DataFrame, k: int = 100) -> pl.DataFrame:
    """Per-request recall — смотрим распределение, а не только глобальное среднее."""
    cand = (
        candidates.filter(pl.col("rank") <= k)
        .group_by("request_id")
        .agg(pl.col("item_id").alias("cand_items"))
    )
    j = cand.join(targets, on="request_id", how="inner")
    return j.select(
        "request_id",
        (pl.col("target_items").list.set_intersection(pl.col("cand_items")).list.len()
         / pl.col("target_items").list.len()).alias("recall_q"),
        pl.col("target_items").list.len().alias("n_tgt"),
    )


# ============================== EDA ==============================

def eda() -> None:
    print("=== EDA ===", flush=True)

    cat = pl.read_parquet(CATALOG)
    print(f"catalog: {cat.height:,} items, "
          f"{cat['microcat_id'].n_unique()} microcat, {cat['region_id'].n_unique()} regions, "
          f"{cat['location_id'].n_unique()} locations")

    h = pl.scan_parquet(HISTORY)
    n_events = h.select(pl.len()).collect().item()
    n_users = h.select(pl.col("user_id").n_unique()).collect().item()
    ev = h.group_by("event_type").agg(pl.len()).collect().sort("len", descending=True)
    print(f"history: {n_events:,} events, {n_users:,} users")
    for row in ev.iter_rows(named=True):
        print(f"  {row['event_type']:<20} {row['len']:>12,}  ({row['len'] / n_events:.1%})")

    tr = h.select(pl.col("event_time_offset_us").min().alias("mn"),
                  pl.col("event_time_offset_us").max().alias("mx")).collect()
    print(f"event_time_offset_us: [{tr['mn'].item() / 86400e6:.1f}, {tr['mx'].item() / 86400e6:.1f}] дней до сбора")

    req = pl.read_parquet(REQUESTS)
    reqx = pl.read_parquet(REQUESTS_EXTRA)
    print(f"requests: {req.height:,}, requests_extra: {reqx.height:,}, "
          f"users in requests: {req['user_id'].n_unique():,}")
    print(f"anchor_view_offset_us: [{req['anchor_view_offset_us'].min() / 86400e6:.1f}, "
          f"{req['anchor_view_offset_us'].max() / 86400e6:.1f}] дней до сбора")

    # размер пула выдачи на запрос (сегмент microcat x region)
    pool = (
        req.join(cat.select(["item_id", "microcat_id", "region_id"]),
                 left_on="anchor_item_id", right_on="item_id", how="left")
        .group_by(["microcat_id", "region_id"]).len()
    )
    seg_sizes = (
        cat.group_by(["microcat_id", "region_id"]).len().rename({"len": "seg_size"})
    )
    ps = (
        req.join(cat.select(["item_id", "microcat_id", "region_id"]),
                 left_on="anchor_item_id", right_on="item_id", how="left")
        .join(seg_sizes, on=["microcat_id", "region_id"], how="left")
        ["seg_size"]
    )
    print(f"pool size per request (microcat x region): mean={ps.mean():.0f} median={ps.median():.0f} "
          f"min={ps.min()} max={ps.max()}, запросов с pool<=10: {(ps <= 10).sum()}")

    # потолок: запросы с валидным таргетом
    targets = load_targets(req)
    n_tgt = targets["target_items"].list.len().sum()
    print(f"запросов с >=1 валидным таргетом: {targets.height:,} / {req.height:,} "
          f"({targets.height / req.height:.1%}), всего таргетов: {n_tgt}")
    tl = targets["target_items"].list.len()
    print(f"таргетов на запрос: mean={tl.mean():.2f} median={tl.median()} max={tl.max()}")

    # сколько юзеров запросов имеют историю
    hist_users = pl.scan_parquet(HISTORY).select("user_id").unique().collect()
    n_with_hist = hist_users.join(req.select("user_id").unique(), on="user_id", how="semi").height
    print(f"юзеров запросов с историей: {n_with_hist:,} / {req['user_id'].n_unique():,}")
    print("=== EDA done ===", flush=True)


# ============================== DIAG: Recall@100 ==============================

def diag() -> None:
    """Диагностика кандидатогенерации: что мерить в первую очередь."""
    print("=== DIAG Recall@100 ===", flush=True)
    requests = pl.read_parquet(REQUESTS)
    targets = load_targets(requests, segment_filter=True)
    targets_nofilter = load_targets(requests, segment_filter=False)

    print(f"[потолок] запросов с >=1 валидным таргетом: {targets.height:,} / {requests.height:,}, "
          f"таргетов всего: {targets['target_items'].list.len().sum()}")

    cand = pl.read_parquet(CANDIDATES)
    cnt = cand.group_by("request_id").len().rename({"len": "n_cand"})
    print(f"[кандидаты] на запрос: mean={cnt['n_cand'].mean():.1f} median={cnt['n_cand'].median()} "
          f"min={cnt['n_cand'].min()} max={cnt['n_cand'].max()}")

    r100 = recall_at_k(cand, targets, k=100)
    print(f"[Recall@100] глобальный (sum hits / sum |R|): {r100:.4f}")

    pr = recall_per_request(cand, targets, k=100)
    print(f"[Recall@100 per-query mean] (официальная формула): {pr['recall_q'].mean():.4f}")
    print(f"[per-request recall] mean={pr['recall_q'].mean():.4f} median={pr['recall_q'].median():.4f}, "
          f"нулей: {(pr['recall_q'] == 0).sum()} / {pr.height}, все покрыты: {(pr['recall_q'] == 1).sum()}")

    r_nofilter = recall_at_k(cand, targets_nofilter, k=100)
    print(f"[Recall@100 без фильтра microcat+region]: {r_nofilter:.4f} "
          f"(цена жёсткого фильтра: {r_nofilter - r100:+.4f})")

    # популярностный бейзлайн: топ-100 популярных в сегменте anchor
    pop = pl.read_parquet(ITEM_POPULARITY)
    cat = pl.read_parquet(CATALOG, columns=["item_id", "microcat_id", "region_id"])
    seg_pop = (
        cat.join(pop, on="item_id", how="inner")
        .sort("pop", descending=True)
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .agg(pl.col("item_id").head(N_CANDIDATES).alias("pop_items"))
    )
    base = (
        requests.join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
        .select("request_id", "anchor_item_id", "microcat_id", "region_id")
        .join(seg_pop, on=["microcat_id", "region_id"], how="left")
        .explode("pop_items")
        .filter(pl.col("pop_items") != pl.col("anchor_item_id"))
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("pop_items").head(N_CANDIDATES).alias("cand_items"))
    )
    base_cand = base.explode("cand_items").rename({"cand_items": "item_id"})
    base_cand = base_cand.with_columns(
        pl.col("item_id").rank(method="ordinal", descending=True).over("request_id").alias("rank")
    )
    r_pop = recall_at_k(base_cand, targets, k=100)
    print(f"[Recall@100 популярностного бейзлайна]: {r_pop:.4f}")

    # user-history channel: таргет уже был в истории юзера до anchor
    hist_pre = (
        pl.scan_parquet(HISTORY)
        .select(["user_id", "item_id", "event_time_offset_us"])
        .join(requests.select(["request_id", "user_id", "anchor_view_offset_us"]).lazy(), on="user_id")
        .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
        # unique AFTER join с request_id: иначе "до anchor" схлопнется в "до любого anchor юзера" (инфляция канала A)
        .select("request_id", "user_id", "item_id")
        .unique()
        .collect()
    )
    t_ex = targets.explode("target_items").rename({"target_items": "t_item"})
    t_ex = t_ex.join(requests.select("request_id", "user_id"), on="request_id")
    n_total = t_ex.height
    n_hist = t_ex.join(hist_pre, left_on=["request_id", "t_item"], right_on=["request_id", "item_id"],
                       how="semi").height
    print(f"[user-history channel] таргетов, уже бывших у юзера до anchor: {n_hist}/{n_total} "
          f"= {n_hist / n_total:.4f}")
    print("=== DIAG done ===", flush=True)


# ============================== STAGE 1: COVISITATION ==============================

def stage_covisitation(user_chunk: int = 100_000) -> None:
    """Две матрицы (session/day): пары событий одного юзера с разрывом <= окна,
    вес = max(w_a, w_b) * exp(-gap/tau), симметричные пары, cosine-нормировка,
    топ-TOPK_NEIGHBORS соседей на айтем (только для anchor-айтемов из запросов).

    Память: история обрабатывается чанками по user_chunk юзеров, пары агрегируются
    на диск (parts), финальный group_by — стримингом. Пик RAM ~ один чанк."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    anchors = pl.concat([
        pl.read_parquet(REQUESTS, columns=["anchor_item_id"]),
        pl.read_parquet(REQUESTS_EXTRA, columns=["anchor_item_id"]),
    ]).unique()

    catalog_ids = pl.read_parquet(CATALOG, columns=["item_id"])

    # популярность айтема — стримингом, без загрузки всей истории
    (pl.scan_parquet(HISTORY)
     .select(["item_id", "event_type"])
     .join(catalog_ids.lazy(), on="item_id", how="semi")
     .with_columns(pl.col("event_type").replace_strict(EVENT_WEIGHTS, default=0.0).cast(pl.Float32).alias("w"))
     .group_by("item_id")
     .agg(pl.col("w").sum().alias("pop"))
     .sink_parquet(str(ITEM_POPULARITY)))
    pop = pl.read_parquet(ITEM_POPULARITY)
    print(f"popularity: {pop.height:,} items", flush=True)

    # чанки юзеров
    all_users = pl.scan_parquet(HISTORY).select("user_id").unique().collect()["user_id"].to_list()
    parts_dir = ARTIFACTS_DIR / "cov_pairs_parts"
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    n_chunks = (len(all_users) + user_chunk - 1) // user_chunk
    for ci in range(n_chunks):
        users_c = all_users[ci * user_chunk:(ci + 1) * user_chunk]
        h = (pl.scan_parquet(HISTORY)
             .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
             .join(catalog_ids.lazy(), on="item_id", how="semi")
             .filter(pl.col("user_id").is_in(users_c))
             .with_columns(pl.col("event_type").replace_strict(EVENT_WEIGHTS, default=0.0)
                           .cast(pl.Float32).alias("w"))
             .sort(["user_id", "event_time_offset_us"], descending=[False, True])
             .collect())
        # пары (i, i+k), k=1..PAIR_SKIP, в обе стороны
        shifts = []
        for k in range(1, PAIR_SKIP + 1):
            shifts += [
                pl.col("item_id").shift(-k).over("user_id").alias(f"item_b{k}"),
                (pl.col("event_time_offset_us")
                 - pl.col("event_time_offset_us").shift(-k).over("user_id")).alias(f"gap{k}"),
                pl.col("w").shift(-k).over("user_id").alias(f"wb{k}"),
            ]
        h = h.with_columns(shifts)
        parts = []
        for k in range(1, PAIR_SKIP + 1):
            p = h.select(
                pl.col("item_id").alias("item_a"),
                pl.col(f"item_b{k}").alias("item_b"),
                pl.max_horizontal(pl.col("w"), pl.col(f"wb{k}")).alias("w"),
                pl.col(f"gap{k}").alias("gap"),
            ).filter(pl.col("item_b").is_not_null() & (pl.col("item_a") != pl.col("item_b")))
            parts.append(p)
            if SYMMETRIC_PAIRS:
                parts.append(p.select(pl.col("item_b").alias("item_a"),
                                      pl.col("item_a").alias("item_b"), "w", "gap"))
        pairs = (pl.concat(parts)
                 .join(anchors, left_on="item_a", right_on="anchor_item_id", how="semi")
                 .join(pop.select(pl.col("item_id").alias("item_b"), "pop"),
                       on="item_b", how="left")
                 .with_columns((pl.col("w") / (1 + pl.col("pop")).log()).alias("w_norm"))
                 .select("item_a", "item_b", "w_norm", "gap"))
        # агрегируем внутри чанка и пишем на диск
        (pairs.group_by(["item_a", "item_b", "gap"]).agg(pl.col("w_norm").sum())
         .lazy().sink_parquet(str(parts_dir / f"part-{ci:04d}.parquet")))
        print(f"chunk {ci + 1}/{n_chunks}: users={len(users_c):,}, pairs={pairs.height:,}", flush=True)

    # финальная агрегация стримингом + нормировка + топ-K по окнам
    out_frames = []
    for name, cfg in WINDOWS.items():
        agg = (
            pl.scan_parquet(str(parts_dir / "*.parquet"))
            .filter(pl.col("gap") <= cfg["gap_us"])
            .with_columns((pl.col("w_norm") * (-pl.col("gap") / cfg["tau_us"]).exp()).alias("wd"))
            .group_by(["item_a", "item_b"])
            .agg(pl.col("wd").sum().alias("w_sum"))
            .join(pop.select(pl.col("item_id").alias("item_a"), pl.col("pop").alias("pop_a")).lazy(),
                  on="item_a", how="left")
            .join(pop.select(pl.col("item_id").alias("item_b"), pl.col("pop").alias("pop_b")).lazy(),
                  on="item_b", how="left")
            .with_columns((pl.col("w_sum") / (pl.col("pop_a") * pl.col("pop_b")).sqrt()).alias("score"))
            .with_columns(pl.col("score").rank(method="ordinal", descending=True).over("item_a").alias("rk"))
            .filter(pl.col("rk") <= TOPK_NEIGHBORS)
            .select(pl.col("item_a").alias("item_id"), pl.col("item_b").alias("neighbor_id"),
                    "score", pl.lit(name).alias("window"))
            .collect()
        )
        print(f"  matrix '{name}': {agg.height:,} neighbors", flush=True)
        out_frames.append(agg)

    pl.concat(out_frames).write_parquet(COVISITATION)
    print(f"saved -> {COVISITATION}", flush=True)


# ============================== STAGE 2: CANDIDATES ==============================

def _build_user_recent(requests: pl.DataFrame, path: Path = USER_RECENT) -> pl.LazyFrame:
    """(request_id, u_item) — последние USER_HIST_ITEMS айтемов юзера строго ДО anchor.
    offset меньше = событие позже; сортируем по offset по возрастанию и берём head = самые поздние."""
    if path.exists():
        return pl.scan_parquet(str(path))
    req_u = requests.select(["request_id", "user_id", "anchor_view_offset_us"])
    (pl.scan_parquet(HISTORY)
     .select(["user_id", "item_id", "event_time_offset_us"])
     .join(req_u.lazy(), on="user_id")
     .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
     .sort(["request_id", "event_time_offset_us"])
     .group_by("request_id", maintain_order=True)
     .agg(pl.col("item_id").head(USER_HIST_ITEMS).alias("u_item"))
     .explode("u_item")
     .sink_parquet(str(path)))
    print(f"user_recent -> {path}", flush=True)
    return pl.scan_parquet(str(path))


def stage_candidates(requests: pl.DataFrame | None = None, out: Path = CANDIDATES) -> None:
    """Каналы (по убыванию приоритета): cov(anchor) -> 2-hop cov от истории юзера ->
    сами айтемы истории юзера -> fallback популярное в сегменте.
    Фильтры: активные, та же microcat+region, не anchor. До N_CANDIDATES на запрос."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    requests = requests if requests is not None else load_requests()  # псевдо-запросы передаём явно (свой кэш user_recent)
    catalog = pl.read_parquet(CATALOG)
    req_seg = (
        requests.join(catalog.select(["item_id", "microcat_id", "region_id"]),
                      left_on="anchor_item_id", right_on="item_id", how="left")
        .rename({"microcat_id": "seg_microcat", "region_id": "seg_region"})
        .select(["request_id", "anchor_item_id", "anchor_view_offset_us", "seg_microcat", "seg_region"])
    )

    cov = pl.read_parquet(COVISITATION)
    cov_pw = cov.pivot(values="score", index=["item_id", "neighbor_id"], on="window",
                       aggregate_function="first").rename({"session": "cov_session", "day": "cov_day"})
    for c in ("cov_session", "cov_day"):
        if c not in cov_pw.columns:
            cov_pw = cov_pw.with_columns(pl.lit(0.0).alias(c))
    cov_pw = cov_pw.with_columns(pl.max_horizontal("cov_session", "cov_day").alias("cov_score"))

    pop = pl.read_parquet(ITEM_POPULARITY)
    seg_pop = (
        catalog.join(pop, on="item_id", how="inner")
        .sort("pop", descending=True)
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .agg(pl.col("item_id").head(SEGMENT_POP_TOP).alias("item_id"),
             pl.col("pop").head(SEGMENT_POP_TOP).alias("pop"))
    )

    # cov матрица в ориентации "u_item -> соседи" для 2-hop канала
    cov_u = cov_pw.rename({"item_id": "u_item", "neighbor_id": "item_id"})
    # отдельный user_recent на набор запросов: иначе кэш от реальных requests молча даст пустой 2hop/hist для псевдо
    user_recent = _build_user_recent(requests, ur_path)

    BATCH = 25_000
    parts_dir = out.parent / (out.stem + "_parts")
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    n = req_seg.height
    for i in range(0, n, BATCH):
        b = i // BATCH
        batch = req_seg.slice(i, BATCH)
        batch_ids = batch["request_id"].to_list()

        # --- канал 1: co-visitation соседи anchor ---
        cand_cov = (
            batch.join(cov_pw, left_on="anchor_item_id", right_on="item_id", how="inner")
            .rename({"neighbor_id": "item_id"})
            .join(catalog.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="left")
            .filter((pl.col("microcat_id") == pl.col("seg_microcat"))
                    & (pl.col("region_id") == pl.col("seg_region"))
                    & (pl.col("item_id") != pl.col("anchor_item_id")))
            .select(["request_id", "item_id", "cov_score", "cov_session", "cov_day"])
            .with_columns(pl.lit("cov").alias("source"))
            .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True)
                          .over("request_id").alias("rank"))
            .filter(pl.col("rank") <= N_CANDIDATES)
        )
        cov_cnt = cand_cov.group_by("request_id").len().rename({"len": "n_cov"})

        # --- канал 2: 2-hop — соседи последних айтемов юзера до anchor ---
        ur_b = user_recent.filter(pl.col("request_id").is_in(batch_ids)).collect()
        cand_2hop = (
            batch.join(ur_b, on="request_id", how="inner")
            .join(cov_u, on="u_item", how="inner")
            .join(catalog.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="left")
            .filter((pl.col("microcat_id") == pl.col("seg_microcat"))
                    & (pl.col("region_id") == pl.col("seg_region"))
                    & (pl.col("item_id") != pl.col("anchor_item_id")))
            .group_by(["request_id", "item_id"])
            .agg(pl.col("cov_score").sum().alias("cov_score"),
                 pl.col("cov_session").max().alias("cov_session"),
                 pl.col("cov_day").max().alias("cov_day"))
            .join(cand_cov.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cov_cnt, on="request_id", how="left")
            .with_columns(pl.col("n_cov").fill_null(0))
            .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True)
                          .over("request_id").alias("r2"))
            .with_columns((pl.col("r2") + pl.col("n_cov")).alias("rank"))
            .filter(pl.col("rank") <= N_CANDIDATES)
            .select("request_id", "item_id", "cov_score", "cov_session", "cov_day",
                    "rank", pl.lit("2hop").alias("source"))
        )
        hop_cnt = cand_2hop.group_by("request_id").len().rename({"len": "n_2hop"})

        # --- канал 3: сами айтемы из истории юзера до anchor ---
        cand_hist = (
            batch.join(ur_b.select(["request_id", "u_item"]), on="request_id", how="inner")
            .rename({"u_item": "item_id"})
            .join(catalog.select(["item_id", "microcat_id", "region_id"]), on="item_id", how="left")
            .filter((pl.col("microcat_id") == pl.col("seg_microcat"))
                    & (pl.col("region_id") == pl.col("seg_region"))
                    & (pl.col("item_id") != pl.col("anchor_item_id")))
            .unique(subset=["request_id", "item_id"])
            .join(cand_cov.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cand_2hop.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cov_cnt, on="request_id", how="left")
            .join(hop_cnt, on="request_id", how="left")
            .with_columns(pl.col("n_cov").fill_null(0), pl.col("n_2hop").fill_null(0))
            .with_columns(pl.col("item_id").rank(method="ordinal").over("request_id").alias("rh"))
            .with_columns((pl.col("rh") + pl.col("n_cov") + pl.col("n_2hop")).alias("rank"))
            .filter(pl.col("rank") <= N_CANDIDATES)
            .select("request_id", "item_id", pl.lit(0.0).alias("cov_score"),
                    pl.lit(0.0).alias("cov_session"), pl.lit(0.0).alias("cov_day"),
                    "rank", pl.lit("hist").alias("source"))
        )
        hist_cnt = cand_hist.group_by("request_id").len().rename({"len": "n_hist"})

        # --- канал 4: fallback популярное в сегменте ---
        cand_pop = (
            batch.join(seg_pop, left_on=["seg_microcat", "seg_region"],
                       right_on=["microcat_id", "region_id"], how="left")
            .explode(["item_id", "pop"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(cand_cov.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cand_2hop.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cand_hist.select(["request_id", "item_id"]), on=["request_id", "item_id"], how="anti")
            .join(cov_cnt, on="request_id", how="left")
            .join(hop_cnt, on="request_id", how="left")
            .join(hist_cnt, on="request_id", how="left")
            .with_columns(pl.col("n_cov").fill_null(0), pl.col("n_2hop").fill_null(0),
                          pl.col("n_hist").fill_null(0))
            .with_columns((pl.col("pop").rank(method="ordinal", descending=True).over("request_id")
                           + pl.col("n_cov") + pl.col("n_2hop") + pl.col("n_hist")).alias("rank"))
            .filter(pl.col("rank") <= N_CANDIDATES)
            .select("request_id", "item_id",
                    pl.col("pop").cast(pl.Float64).alias("cov_score"),
                    pl.lit(0.0).alias("cov_session"), pl.lit(0.0).alias("cov_day"),
                    "rank", pl.lit("pop").alias("source"))
        )
        cand_cov = cand_cov.select(["request_id", "item_id", "cov_score", "cov_session", "cov_day",
                                    "rank", "source"])
        pl.concat([cand_cov, cand_2hop, cand_hist, cand_pop], how="diagonal_relaxed") \
            .sort(["request_id", "rank"]) \
            .write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}/{(n + BATCH - 1) // BATCH}: ok", flush=True)

    pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(str(out))
    cnt = pl.scan_parquet(str(out)).group_by("request_id").len().collect()
    print(f"saved candidates: {cnt.height:,} requests, медиана {cnt['len'].median()} кандидатов -> {out}",
          flush=True)


# ============================== STAGE 3: FEATURES ==============================

def _prepare_hist_req(request_users: pl.Series, path: Path = HIST_REQ) -> None:
    if path.exists():
        return
    (pl.scan_parquet(HISTORY)
     .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
     .filter(pl.col("user_id").is_in(request_users.to_list()))
     .sink_parquet(str(path)))
    print(f"hist_req -> {path}", flush=True)


def _build_item_time_stats() -> None:
    if ITEM_TIME_STATS.exists():
        return
    (pl.scan_parquet(HISTORY)
     .select(["item_id", "event_type", "event_time_offset_us"])
     .with_columns(pl.col("event_type").replace_strict(EVENT_WEIGHTS, default=0.0)
                   .cast(pl.Float64).alias("w"))
     .with_columns((pl.col("event_time_offset_us") // HOUR_US).cast(pl.Int32).alias("bucket"))
     .group_by(["item_id", "bucket"])
     .agg(pl.col("w").sum().cast(pl.Float32).alias("w_sum"), pl.len().cast(pl.UInt32).alias("n"))
     .sort(["item_id", "bucket"])
     .with_columns(pl.col("w_sum").cum_sum().over("item_id").alias("pop_cum"),
                   pl.col("n").cum_sum().over("item_id").alias("n_cum"))
     .select(["item_id", "bucket", "pop_cum", "n_cum"])
     .sink_parquet(str(ITEM_TIME_STATS)))
    print(f"item_time_stats -> {ITEM_TIME_STATS}", flush=True)


def stage_features(requests: pl.DataFrame, candidates_path: Path = CANDIDATES,
                   out: Path = FEATURES, hist_req_path: Path = HIST_REQ) -> None:
    """Фичи пары (request, candidate) строго до anchor. Батчи по request_id."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    catalog = pl.read_parquet(CATALOG, columns=["item_id", "location_id"])
    _prepare_hist_req(requests["user_id"].unique(), hist_req_path)
    _build_item_time_stats()

    parts_dir = out.parent / (out.stem + "_parts")
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    req_ids = requests["request_id"].to_list()
    BATCH = 10_000
    cand = pl.scan_parquet(str(candidates_path))
    for b, i in enumerate(range(0, len(req_ids), BATCH)):
        batch_req = req_ids[i:i + BATCH]
        cb = cand.filter(pl.col("request_id").is_in(batch_req)).collect()
        cb = cb.join(requests.select(["request_id", "user_id", "anchor_item_id",
                                      "anchor_view_offset_us"]), on="request_id", how="left")

        cat = catalog
        cb = cb.join(cat.rename({"location_id": "cand_location"}), on="item_id", how="left")
        cb = cb.join(cat.rename({"item_id": "anchor_item_id", "location_id": "anchor_location"}),
                     on="anchor_item_id", how="left")
        cb = cb.with_columns((pl.col("cand_location") == pl.col("anchor_location"))
                             .cast(pl.Int8).alias("same_location"))

        cb = cb.with_columns((pl.col("anchor_view_offset_us") // HOUR_US).cast(pl.Int32)
                             .alias("anchor_bucket"))
        stats_b = (pl.scan_parquet(str(ITEM_TIME_STATS))
                   .filter(pl.col("item_id").is_in(cb["item_id"].unique().to_list()))
                   .collect())
        pop = (cb.select(["request_id", "item_id", "anchor_bucket"])
               .join(stats_b, on="item_id", how="inner")
               .filter(pl.col("bucket") <= pl.col("anchor_bucket"))
               .group_by(["request_id", "item_id"])
               .agg(pl.col("pop_cum").max().alias("pop_at_anchor"),
                    pl.col("n_cum").max().alias("n_events_at_anchor")))
        cb = cb.join(pop, on=["request_id", "item_id"], how="left").with_columns([
            pl.col("pop_at_anchor").fill_null(0.0), pl.col("n_events_at_anchor").fill_null(0)])

        pairs = cb.select(["request_id", "user_id", "item_id", "anchor_view_offset_us"]).unique()
        uh = (pl.scan_parquet(str(hist_req_path))
              .filter(pl.col("user_id").is_in(cb["user_id"].unique().to_list()))
              .join(pairs.lazy(), on=["user_id", "item_id"], how="inner")
              .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
              .group_by(["request_id", "item_id"])
              .agg((pl.col("event_type") == "view").any().alias("user_viewed"),
                   (pl.col("event_type") == "favorite").any().alias("user_faved"))
              .collect())
        cb = cb.join(uh, on=["request_id", "item_id"], how="left").with_columns([
            pl.col("user_viewed").fill_null(False).cast(pl.Int8),
            pl.col("user_faved").fill_null(False).cast(pl.Int8)])

        feats = cb.select(["request_id", "item_id"] + FEATURE_COLS).with_columns([
            pl.col("cov_score").fill_null(0.0), pl.col("cov_session").fill_null(0.0),
            pl.col("cov_day").fill_null(0.0)])
        feats.write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}: {feats.height:,} pairs", flush=True)

    pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(str(out))
    print(f"saved -> {out}", flush=True)


# ============================== STAGE 4: TRAIN RANKER ==============================

def stage_train(requests: pl.DataFrame, features_path: Path = FEATURES,
                val_frac: float = 0.2, split: str = "random", max_requests: int = 0) -> None:
    """CatBoost ranker. Таргет: ftm@24h после anchor. Сплит по request_id:
    random или time (последние val_frac по времени — честнее для temporальных данных)."""
    import numpy as np
    from catboost import CatBoostRanker, Pool

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    if max_requests and requests.height > max_requests:
        requests = requests.sample(max_requests, seed=42)
        print(f"train subsample: {requests.height:,} requests", flush=True)
    req_ids = requests["request_id"].to_list()

    feats = (pl.scan_parquet(str(features_path))
             .filter(pl.col("request_id").is_in(req_ids))
             .with_columns(pl.col("request_id").cast(pl.String))
             .collect())
    targets = load_targets(requests)
    print(f"targets: {targets.height:,} requests with target, "
          f"{targets['target_items'].list.len().sum():,} target pairs", flush=True)
    tgt_ex = (targets.with_columns(pl.col("request_id").cast(pl.String))
              .explode("target_items")
              .select(pl.col("request_id"), pl.col("target_items").cast(pl.Int64).alias("item_id"))
              .with_columns(pl.lit(1).alias("label"))
              .unique(subset=["request_id", "item_id"]))
    feats = feats.with_columns(pl.col("item_id").cast(pl.Int64))
    print(f"feats dtypes: {dict(zip(feats.columns, feats.dtypes))}", flush=True)
    print("sample feats request_id:", feats["request_id"].head(3).to_list(),
          " tgt request_id:", tgt_ex["request_id"].head(3).to_list(), flush=True)
    n_rid = (feats.select("request_id").unique()
             .join(tgt_ex.select("request_id").unique(), on="request_id", how="inner").height)
    print(f"пересечение по request_id: {n_rid:,}", flush=True)
    print("feats по source:", feats.group_by("source").len().sort("source").rows(), flush=True)
    rid0 = tgt_ex["request_id"][0]
    t0 = tgt_ex.filter(pl.col("request_id") == rid0)["item_id"].to_list()
    f0 = set(feats.filter(pl.col("request_id") == rid0)["item_id"].to_list())
    print(f"request {rid0}: targets={t0}, кандидатов={len(f0)}, "
          f"таргеты в кандидатах: {[t in f0 for t in t0]}", flush=True)
    item_global = (feats.select("item_id").unique()
                   .join(tgt_ex.select("item_id").unique(), on="item_id", how="inner").height)
    print(f"глобальное пересечение item_id: {item_global:,} из {tgt_ex['item_id'].n_unique():,} уникальных таргетов", flush=True)
    common = (tgt_ex.select("request_id").unique()
              .join(feats.select("request_id").unique(), on="request_id", how="inner"))
    rid1 = common["request_id"][0]
    t1 = tgt_ex.filter(pl.col("request_id") == rid1)["item_id"].to_list()
    f1 = feats.filter(pl.col("request_id") == rid1)
    print(f"request {rid1}: targets={t1}, n_cand={f1.height}, по source={f1.group_by('source').len().rows()}",
          flush=True)
    print("  таргеты в кандидатах:", [t in set(f1['item_id'].to_list()) for t in t1], flush=True)
    feats = (feats.join(tgt_ex, on=["request_id", "item_id"], how="left")
             .with_columns(pl.col("label").fill_null(0).cast(pl.Int8)))
    print(f"positives: {feats['label'].sum():,} / {feats.height:,}", flush=True)

    if split == "time":
        # меньше offset = позже: val = самые поздние val_frac запросов
        ordered = requests.sort("anchor_view_offset_us", descending=False)["request_id"].to_list()
        n_val = int(len(ordered) * val_frac)
        val_ids = set(ordered[:n_val])
    else:
        rng = np.random.default_rng(42)
        uniq = np.array(req_ids)
        rng.shuffle(uniq)
        val_ids = set(uniq[:int(len(uniq) * val_frac)].tolist())
    is_val = feats["request_id"].is_in(list(val_ids))
    train, val = feats.filter(~is_val), feats.filter(is_val)
    print(f"split={split}: train {train.height:,} pairs, val {val.height:,} pairs", flush=True)

    CAT_FEATURES = ["source"]
    tr_pool = Pool(train.select(FEATURE_COLS).to_pandas(), train["label"].to_numpy(),
                   group_id=train["request_id"].to_numpy(), cat_features=CAT_FEATURES)
    va_pool = Pool(val.select(FEATURE_COLS).to_pandas(), val["label"].to_numpy(),
                   group_id=val["request_id"].to_numpy(), cat_features=CAT_FEATURES)

    model = CatBoostRanker(iterations=300, learning_rate=0.1, depth=6, loss_function="YetiRank",
                           eval_metric="NDCG:top=10", random_seed=42, verbose=50,
                           early_stopping_rounds=50)
    model.fit(tr_pool, eval_set=va_pool)

    val = val.with_columns(pl.lit(model.predict(va_pool)).alias("score"))
    preds = (val.sort(["request_id", "score"], descending=[False, True])
             .group_by("request_id", maintain_order=True)
             .agg(pl.col("item_id").alias("item_ids"))
             .select(["request_id", "item_ids"]))
    r1 = evaluate(preds, targets, k=10, only_with_target=True)
    r2 = evaluate(preds, targets, k=10, only_with_target=False)
    print(f"NDCG@10 val (только запросы с таргетом, n={r1['n_scored']}): {r1['ndcg@10']:.4f}", flush=True)
    print(f"NDCG@10 val (все запросы, n={r2['n_scored']}): {r2['ndcg@10']:.4f}", flush=True)
    model.save_model(str(RANKER_MODEL))
    print(f"model -> {RANKER_MODEL}", flush=True)


# ============================== STAGE 5: SUBMISSION ==============================

def stage_submit(main_only: bool = False, limit: int = 0) -> None:
    from catboost import CatBoostRanker

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    requests = load_requests(main_only=main_only)
    if limit:
        requests = requests.head(limit)
    req_ids = requests["request_id"].to_list()

    if not USER_FTM.exists():
        (pl.scan_parquet(HISTORY)
         .select(["user_id", "item_id", "event_type"])
         .filter(pl.col("event_type") == "first_text_message")
         .select(["user_id", "item_id"])
         .sink_parquet(str(USER_FTM)))
    ftm = pl.read_parquet(USER_FTM).unique()

    model = CatBoostRanker()
    model.load_model(str(RANKER_MODEL))

    parts_dir = ARTIFACTS_DIR / "submission_parts"
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob("*.parquet"):
        f.unlink()

    req_info = requests.select(["request_id", "user_id"])
    feats = pl.scan_parquet(str(FEATURES))
    BATCH = 25_000
    for b, i in enumerate(range(0, len(req_ids), BATCH)):
        batch_req = req_ids[i:i + BATCH]
        df = (feats.filter(pl.col("request_id").is_in(batch_req)).collect()
              .join(req_info, on="request_id", how="left"))
        if df.height == 0:
            continue
        df = df.with_columns(pl.lit(model.predict(df.select(FEATURE_COLS).to_pandas())).alias("score"))
        df = df.join(ftm, on=["user_id", "item_id"], how="anti")
        top = (df.sort(["request_id", "score"], descending=[False, True])
               .group_by("request_id", maintain_order=True)
               .agg(pl.col("item_id").head(TOP_K).alias("item_ids")))
        top.write_parquet(parts_dir / f"part-{b:04d}.parquet")
        print(f"batch {b + 1}: {top.height:,} requests", flush=True)

    all_preds = pl.scan_parquet(str(parts_dir / "*.parquet"))
    req_main = set(pl.read_parquet(REQUESTS)["request_id"].to_list())
    for path, mask in [
        (SUBMISSIONS_DIR / "answer.csv", pl.col("request_id").is_in(list(req_main))),
        (SUBMISSIONS_DIR / "answer_extra.csv", pl.col("request_id").is_in(req_ids)),
    ]:
        out = (all_preds.filter(mask)
               .select(["request_id",
                        pl.col("item_ids").list.eval(pl.element().cast(pl.String)).list.join(" ")
                        .alias("item_ids")])
               .collect().sort("request_id"))
        out.write_csv(str(path))
        print(f"saved {out.height:,} rows -> {path}", flush=True)


def build_pseudo_requests(n_users: int = 200_000, n_anchors: int = 2_000_000, seed: int = 42) -> pl.DataFrame:
    """Псевдо-запросы из истории: случайные view-события как anchor'ы."""
    users = pl.scan_parquet(HISTORY).select("user_id").unique().collect().sample(n_users, seed=seed)
    h = (pl.scan_parquet(HISTORY)
         .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("user_id").is_in(users["user_id"].to_list()))
         .collect())
    views = h.filter(pl.col("event_type") == "view")
    return (views.sample(min(n_anchors, views.height), seed=seed)
            # request_id как String: в requests он String, иначе join с артефактами даст 0 совпадений
            .select(pl.int_range(0, pl.len()).cast(pl.String).alias("request_id"), "user_id",
                    pl.col("item_id").alias("anchor_item_id"),
                    pl.col("event_time_offset_us").alias("anchor_view_offset_us")))


def stage_train_pseudo(n_users: int = 200_000, n_anchors: int = 2_000_000,
                       val_frac: float = 0.2, seed: int = 42) -> None:
    """Обучение ранкера на псевдо-запросах из истории (на реальных requests после фикса
    времени наблюдаемых таргетов единицы). Time split: val = последние val_frac по времени."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    pseudo = build_pseudo_requests(n_users, n_anchors, seed)
    pseudo.write_parquet(PSEUDO_REQUESTS)
    print(f"pseudo requests: {pseudo.height:,} -> {PSEUDO_REQUESTS}", flush=True)
    if not PSEUDO_CANDIDATES.exists():
        stage_candidates(pseudo, out=PSEUDO_CANDIDATES)
    else:
        print(f"pseudo candidates уже есть: {PSEUDO_CANDIDATES}", flush=True)
    if not PSEUDO_FEATURES.exists():
        stage_features(pseudo, PSEUDO_CANDIDATES, PSEUDO_FEATURES, PSEUDO_HIST_REQ)
    else:
        print(f"pseudo features уже есть: {PSEUDO_FEATURES}", flush=True)
    stage_train(pseudo, PSEUDO_FEATURES, val_frac=val_frac, split="time", max_requests=400_000)


# ============================== CLI ==============================

def main() -> None:
    ap = argparse.ArgumentParser(description="Avito i2i pipeline (all-in-one)")
    ap.add_argument("stage", choices=["eda", "diag", "covisitation", "candidates", "features",
                                      "train", "train_pseudo", "submit", "all"])
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split", choices=["random", "time"], default="random")
    args = ap.parse_args()

    if args.stage == "eda":
        eda()
    elif args.stage == "diag":
        diag()
    elif args.stage == "covisitation":
        stage_covisitation()
    elif args.stage == "candidates":
        stage_candidates()
    elif args.stage == "features":
        stage_features(load_requests())
    elif args.stage == "train":
        stage_train(pl.read_parquet(REQUESTS), val_frac=args.val_frac, split=args.split)
    elif args.stage == "train_pseudo":
        stage_train_pseudo(val_frac=args.val_frac)
    elif args.stage == "submit":
        stage_submit(main_only=args.main_only, limit=args.limit)
    elif args.stage == "all":
        stage_covisitation()
        stage_candidates()
        stage_features(load_requests())
        stage_train_pseudo(val_frac=args.val_frac)
        stage_submit()


if __name__ == "__main__":
    main()
