"""Компактный two-stage пайплайн: cov-матрица -> кандидаты (RRF) -> фичи -> CatBoost -> answer.csv."""
import math
from pathlib import Path

import polars as pl
import yaml

CFG = yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
DATA = Path(CFG["data_dir"])
ART = Path(CFG["artifacts_dir"])
SUB = Path(CFG["submissions_dir"])
CATALOG, HISTORY = DATA / "catalog.parquet", DATA / "history.parquet"
REQUESTS, REQUESTS_EXTRA = DATA / "requests.parquet", DATA / "requests_extra.parquet"
HOUR = 3_600_000_000
W = CFG["windows"]


def load_requests():
    return (pl.concat([pl.read_parquet(REQUESTS), pl.read_parquet(REQUESTS_EXTRA)])
            .unique(subset=["request_id"]).sort("request_id"))


def load_targets(requests, graded=False):
    """Таргет: ftm в 24ч после anchor (event_off < anchor_off). graded: rel=2 ftm, 1=any action."""
    ev = pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"]).collect()
    j = requests.join(ev, on="user_id", how="left").filter(
        (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
        & (pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us") <= CFG["target_window_us"]))
    if not graded:
        j = j.filter(pl.col("event_type") == "first_text_message")
    j = j.with_columns(pl.when(pl.col("event_type") == "first_text_message").then(2).otherwise(1)
                       .alias("rel") if graded else pl.lit(1).alias("rel"))
    cat = pl.read_parquet(str(CATALOG), columns=["item_id", "microcat_id", "region_id"])
    rc = (requests.join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
          .select("request_id", pl.col("microcat_id").alias("a_mc"), pl.col("region_id").alias("a_reg")))
    t = (j.select("request_id", "anchor_item_id", "item_id", "rel")
         .join(cat.select(pl.col("item_id"), pl.col("microcat_id").alias("t_mc"),
                          pl.col("region_id").alias("t_reg")), on="item_id", how="left")
         .join(rc, on="request_id")
         .filter((pl.col("t_mc") == pl.col("a_mc")) & (pl.col("t_reg") == pl.col("a_reg"))
                 & (pl.col("item_id") != pl.col("anchor_item_id"))))
    return t.group_by("request_id").agg(pl.col("item_id").unique().alias("target_items"),
                                        pl.col("rel").max().alias("rel_max") if graded else pl.lit(1).alias("rel_max"))


def ndcg_at_k(rels, k=10):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, sum(1 for r in rels if r > 0))))
    return dcg / idcg if idcg else 0.0


def evaluate(preds, targets, k=10):
    tm = dict(zip(targets["request_id"].to_list(), targets["target_items"].to_list()))
    sc = [ndcg_at_k([1 if i in set(tm.get(r, [])) else 0 for i in its], k)
          for r, its in zip(preds["request_id"].to_list(), preds["item_ids"].to_list())]
    return sum(sc) / len(sc) if sc else 0.0


def stage_cov():
    """Co-visitation матрица чанками по юзерам (пары на диск). Симметричная, направление не важно."""
    out = ART / "covisitation.parquet"
    if out.exists():
        return print("covisitation: кэш")
    ART.mkdir(exist_ok=True)
    anchors = pl.concat([pl.read_parquet(str(REQUESTS), columns=["anchor_item_id"]),
                         pl.read_parquet(str(REQUESTS_EXTRA), columns=["anchor_item_id"])]).unique()
    cat_ids = pl.read_parquet(str(CATALOG), columns=["item_id"])
    (pl.scan_parquet(str(HISTORY)).select(["item_id", "event_type"])
     .join(cat_ids.lazy(), on="item_id", how="semi")
     .with_columns(pl.col("event_type").replace_strict({"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}, default=0.0).alias("w"))
     .group_by("item_id").agg(pl.col("w").sum().alias("pop")).sink_parquet(str(ART / "item_popularity.parquet")))
    pop = pl.read_parquet(str(ART / "item_popularity.parquet"))
    users = pl.scan_parquet(str(HISTORY)).select("user_id").unique().collect()["user_id"].to_list()
    parts = ART / "cov_parts"; parts.mkdir(exist_ok=True)
    ch = CFG["cov_user_chunk"]
    for ci in range(0, len(users), ch):
        uc = users[ci:ci + ch]
        h = (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
             .join(cat_ids.lazy(), on="item_id", how="semi")
             .filter(pl.col("user_id").is_in(uc))
             .with_columns(pl.col("event_type").replace_strict({"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}, default=0.0).cast(pl.Float32).alias("w"))
             .sort(["user_id", "event_time_offset_us"], descending=[False, True]).collect())
        sh = []
        for k in range(1, CFG["pair_skip"] + 1):
            sh += [pl.col("item_id").shift(-k).over("user_id").alias(f"b{k}"),
                   (pl.col("event_time_offset_us") - pl.col("event_time_offset_us").shift(-k).over("user_id")).alias(f"g{k}"),
                   pl.col("w").shift(-k).over("user_id").alias(f"wb{k}")]
        h = h.with_columns(sh)
        ps = []
        for k in range(1, CFG["pair_skip"] + 1):
            p = h.select(pl.col("item_id").alias("a"), pl.col(f"b{k}").alias("b"),
                         pl.max_horizontal(pl.col("w"), pl.col(f"wb{k}")).alias("w"), pl.col(f"g{k}").alias("g")) \
                 .filter(pl.col("b").is_not_null() & (pl.col("a") != pl.col("b")))
            ps += [p, p.select(pl.col("b").alias("a"), pl.col("a").alias("b"), "w", "g")]
        pairs = (pl.concat(ps).join(anchors, left_on="a", right_on="anchor_item_id", how="semi")
                 .join(pop.select(pl.col("item_id").alias("b"), "pop"), on="b", how="left")
                 .with_columns((pl.col("w") / (1 + pl.col("pop")).log()).alias("wn"))
                 .select("a", "b", "wn", "g"))
        (pairs.group_by(["a", "b", "g"]).agg(pl.col("wn").sum())
         .lazy().sink_parquet(str(parts / f"p{ci:05d}.parquet")))
        print(f"cov chunk {ci // ch + 1}", flush=True)
    frames = []
    for name, c in W.items():
        agg = (pl.scan_parquet(str(parts / "*.parquet")).filter(pl.col("g") <= c["gap_us"])
               .with_columns((pl.col("wn") * (-pl.col("g") / c["tau_us"]).exp()).alias("wd"))
               .group_by(["a", "b"]).agg(pl.col("wd").sum().alias("s"))
               .join(pop.select(pl.col("item_id").alias("a"), pl.col("pop").alias("pa")).lazy(), on="a")
               .join(pop.select(pl.col("item_id").alias("b"), pl.col("pop").alias("pb")).lazy(), on="b")
               .with_columns((pl.col("s") / (pl.col("pa") * pl.col("pb")).sqrt()).alias("score"))
               .with_columns(pl.col("score").rank(method="ordinal", descending=True).over("a").alias("rk"))
               .filter(pl.col("rk") <= CFG["topk_neighbors"])
               .select(pl.col("a").alias("item_id"), pl.col("b").alias("neighbor_id"), "score", pl.lit(name).alias("window"))
               .collect())
        frames.append(agg)
    pl.concat(frames).write_parquet(str(out))
    print(f"covisitation -> {out}")


def stage_candidates(requests=None, out=None):
    out = out or ART / "candidates.parquet"
    if out.exists():
        return print(f"candidates: кэш ({out.name})")
    requests = requests if requests is not None else load_requests()
    ART.mkdir(exist_ok=True)
    cat = pl.read_parquet(str(CATALOG))
    pop = pl.read_parquet(str(ART / "item_popularity.parquet"))
    cov = pl.read_parquet(str(ART / "covisitation.parquet"))
    covp = cov.pivot(values="score", index=["item_id", "neighbor_id"], on="window", aggregate_function="first") \
             .rename({"session": "cs", "day": "cd"})
    for c in ("cs", "cd"):
        if c not in covp.columns:
            covp = covp.with_columns(pl.lit(0.0).alias(c))
    covp = covp.with_columns(pl.max_horizontal("cs", "cd").alias("cov_score"))
    covu = covp.rename({"item_id": "u_item", "neighbor_id": "item_id"})
    seg_pop = (cat.join(pop, on="item_id").sort("pop", descending=True)
               .group_by(["microcat_id", "region_id"], maintain_order=True)
               .agg(pl.col("item_id").head(CFG["segment_pop_top"]).alias("items"),
                    pl.col("pop").head(CFG["segment_pop_top"]).alias("pops")).explode(["items", "pops"]))
    loc_pop = (cat.join(pop, on="item_id").sort("pop", descending=True)
               .group_by(["microcat_id", "region_id", "location_id"], maintain_order=True)
               .agg(pl.col("item_id").head(100).alias("items"),
                    pl.col("pop").head(100).alias("pops")).explode(["items", "pops"]))
    req = (requests.join(cat.select(["item_id", "microcat_id", "region_id", "location_id"]),
                        left_on="anchor_item_id", right_on="item_id", how="left")
           .rename({"microcat_id": "smc", "region_id": "sreg", "location_id": "sloc"})
           .select(["request_id", "anchor_item_id", "smc", "sreg", "sloc"]))
    urp = out.parent / (out.stem + "_user_recent.parquet")
    if not urp.exists():
        (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_time_offset_us"])
         .join(requests.select(["request_id", "user_id", "anchor_view_offset_us"]).lazy(), on="user_id")
         .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
         .sort(["request_id", "event_time_offset_us"])
         .group_by("request_id", maintain_order=True)
         .agg(pl.col("item_id").head(CFG["user_hist_items"]).alias("u")).explode("u")
         .sink_parquet(str(urp)))
    ur = pl.scan_parquet(str(urp))
    B = CFG["batch_candidates"]
    parts = out.parent / (out.stem + "_parts"); parts.mkdir(exist_ok=True)
    ids = req["request_id"].to_list()
    cs = cat.select(["item_id", "microcat_id", "region_id"])
    K, RRF = CFG["n_candidates"], CFG["rrf_k"]
    for bi, i in enumerate(range(0, len(ids), B)):
        b = req.slice(i, B); bids = b["request_id"].to_list()
        def ok(d):
            return d.join(cs, on="item_id", how="left").filter(
                (pl.col("microcat_id") == pl.col("smc")) & (pl.col("region_id") == pl.col("sreg"))
                & (pl.col("item_id") != pl.col("anchor_item_id")))
        def rrf(d, s):
            return d.with_columns((1.0 / (RRF + pl.col(s).rank(method="ordinal", descending=True).over("request_id"))).alias("rrf"))
        c1 = rrf(ok(b.join(covp, left_on="anchor_item_id", right_on="item_id", how="inner").rename({"neighbor_id": "item_id"})), "cov_score") \
             .select("request_id", "item_id", "cov_score", "cs", "cd", "rrf", pl.lit("cov").alias("source"))
        ub = ur.filter(pl.col("request_id").is_in(bids)).collect()
        c2 = (b.join(ub, on="request_id").join(covu, on="u_item", how="inner").pipe(ok)
              .group_by(["request_id", "item_id"]).agg(pl.col("cov_score").sum().alias("cov_score"),
                  pl.col("cs").max().alias("cs"), pl.col("cd").max().alias("cd")).pipe(lambda d: rrf(d, "cov_score"))
              .select("request_id", "item_id", "cov_score", "cs", "cd", "rrf", pl.lit("2hop").alias("source")))
        c3 = (b.join(ub.select(["request_id", "u"]), on="request_id").rename({"u": "item_id"}).pipe(ok)
              .unique(subset=["request_id", "item_id"])
              .with_columns(pl.lit(1.0).alias("rrf"), pl.lit(0.0).alias("cov_score"),
                            pl.lit(0.0).alias("cs"), pl.lit(0.0).alias("cd"), pl.lit("hist").alias("source"))
              .select("request_id", "item_id", "cov_score", "cs", "cd", "rrf", "source"))
        c4 = (b.join(seg_pop, left_on=["smc", "sreg"], right_on=["microcat_id", "region_id"], how="left")
              .filter(pl.col("items") != pl.col("anchor_item_id")).pipe(lambda d: rrf(d, "pops"))
              .select("request_id", pl.col("items").alias("item_id"), pl.col("pops").cast(pl.Float64).alias("cov_score"),
                      pl.lit(0.0).alias("cs"), pl.lit(0.0).alias("cd"), "rrf", pl.lit("pop").alias("source")))
        c5 = (b.join(loc_pop, left_on=["smc", "sreg", "sloc"], right_on=["microcat_id", "region_id", "location_id"], how="left")
              .filter(pl.col("items") != pl.col("anchor_item_id")).pipe(lambda d: rrf(d, "pops"))
              .select("request_id", pl.col("items").alias("item_id"), pl.col("pops").cast(pl.Float64).alias("cov_score"),
                      pl.lit(0.0).alias("cs"), pl.lit(0.0).alias("cd"), "rrf", pl.lit("loc").alias("source")))
        top = (pl.concat([c1, c2, c3, c4, c5]).group_by(["request_id", "item_id"])
               .agg(pl.col("rrf").sum().alias("rrf"), pl.col("cov_score").max().alias("cov_score"),
                    pl.col("cs").max().alias("cs"), pl.col("cd").max().alias("cd"), pl.col("source").first().alias("source"))
               .with_columns(pl.col("rrf").rank(method="ordinal", descending=True).over("request_id").alias("rank"))
               .filter(pl.col("rank") <= K))
        top.write_parquet(parts / f"p{bi:04d}.parquet")
        if (bi + 1) % 10 == 0:
            print(f"cand batch {bi + 1}", flush=True)
    pl.scan_parquet(str(parts / "*.parquet")).sink_parquet(str(out))
    print(f"candidates -> {out}")


FEATURE_COLS = ["cov_score", "cov_session", "cov_day", "rank", "source", "pop_at_anchor",
                "n_events_at_anchor", "user_viewed", "user_faved", "same_location"]


def stage_features(requests, cand_path, out):
    if Path(out).exists():
        return print(f"features: кэш ({Path(out).name})")
    ART.mkdir(exist_ok=True)
    hrp = ART / (Path(out).stem + "_hist_req.parquet")
    if not hrp.exists():
        (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("user_id").is_in(requests["user_id"].unique().to_list()))
         .sink_parquet(str(hrp)))
    stp = ART / "item_time_stats.parquet"
    if not stp.exists():
        (pl.scan_parquet(str(HISTORY)).select(["item_id", "event_type", "event_time_offset_us"])
         .with_columns(pl.col("event_type").replace_strict({"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}, default=0.0).alias("w"))
         .with_columns((pl.col("event_time_offset_us") // HOUR).cast(pl.Int32).alias("bucket"))
         .group_by(["item_id", "bucket"]).agg(pl.col("w").sum().alias("ws"), pl.len().alias("n"))
         .sort(["item_id", "bucket"])
         .with_columns(pl.col("ws").cum_sum().over("item_id").alias("pc"),
                       pl.col("n").cum_sum().over("item_id").alias("nc"))
         .select(["item_id", "bucket", "pc", "nc"]).sink_parquet(str(stp)))
    cat = pl.read_parquet(str(CATALOG), columns=["item_id", "location_id"])
    parts = Path(out).parent / (Path(out).stem + "_parts"); parts.mkdir(exist_ok=True)
    ids = requests["request_id"].to_list()
    B = CFG["batch_features"]
    cand = pl.scan_parquet(str(cand_path))
    for bi, i in enumerate(range(0, len(ids), B)):
        br = ids[i:i + B]
        cb = (cand.filter(pl.col("request_id").is_in(br)).collect()
              .join(requests.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]),
                    on="request_id", how="left"))
        cb = (cb.join(cat.rename({"location_id": "cloc"}), on="item_id", how="left")
              .join(cat.rename({"item_id": "anchor_item_id", "location_id": "aloc"}), on="anchor_item_id", how="left")
              .with_columns((pl.col("cloc") == pl.col("aloc")).cast(pl.Int8).alias("same_location"))
              .with_columns((pl.col("anchor_view_offset_us") // HOUR).cast(pl.Int32).alias("ab")))
        sb = pl.scan_parquet(str(stp)).filter(pl.col("item_id").is_in(cb["item_id"].unique().to_list())).collect()
        pp = (cb.select(["request_id", "item_id", "ab"]).join(sb, on="item_id", how="inner")
              .filter(pl.col("bucket") <= pl.col("ab")).group_by(["request_id", "item_id"])
              .agg(pl.col("pc").max().alias("pop_at_anchor"), pl.col("nc").max().alias("n_events_at_anchor")))
        cb = cb.join(pp, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("pop_at_anchor").fill_null(0.0), pl.col("n_events_at_anchor").fill_null(0))
        pairs = cb.select(["request_id", "user_id", "item_id", "anchor_view_offset_us"]).unique()
        uh = (pl.scan_parquet(str(hrp)).filter(pl.col("user_id").is_in(cb["user_id"].unique().to_list()))
              .join(pairs.lazy(), on=["user_id", "item_id"], how="inner")
              .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
              .group_by(["request_id", "item_id"])
              .agg((pl.col("event_type") == "view").any().alias("user_viewed"),
                   (pl.col("event_type") == "favorite").any().alias("user_faved")).collect())
        cb = cb.join(uh, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("user_viewed").fill_null(False).cast(pl.Int8), pl.col("user_faved").fill_null(False).cast(pl.Int8))
        cb.select(["request_id", "item_id"] + FEATURE_COLS).write_parquet(parts / f"p{bi:04d}.parquet")
        if (bi + 1) % 20 == 0:
            print(f"feat batch {bi + 1}", flush=True)
    pl.scan_parquet(str(parts / "*.parquet")).sink_parquet(str(out))
    print(f"features -> {out}")


def build_pseudo():
    p = ART / "pseudo_requests.parquet"
    if p.exists():
        return pl.read_parquet(str(p))
    users = pl.scan_parquet(str(HISTORY)).select("user_id").unique().collect().sample(CFG["pseudo_users"], seed=CFG["seed"])
    h = (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("user_id").is_in(users["user_id"].to_list())).collect())
    views = h.filter(pl.col("event_type") == "view")
    out = (views.sample(min(CFG["pseudo_anchors"], views.height), seed=CFG["seed"])
           .select(pl.int_range(0, pl.len()).cast(pl.String).alias("request_id"), "user_id",
                   pl.col("item_id").alias("anchor_item_id"),
                   pl.col("event_time_offset_us").alias("anchor_view_offset_us")))
    out.write_parquet(str(p))
    return out


def stage_train():
    from catboost import CatBoostRanker, Pool
    model_path = ART / "ranker.cbm"
    pseudo = build_pseudo()
    pc, pf = ART / "pseudo_candidates.parquet", ART / "pseudo_features.parquet"
    if not pc.exists():
        stage_candidates(pseudo, out=pc)
    if not pf.exists():
        stage_features(pseudo, pc, pf)
    if CFG["max_train_requests"] and pseudo.height > CFG["max_train_requests"]:
        pseudo = pseudo.sample(CFG["max_train_requests"], seed=CFG["seed"])
    feats = (pl.scan_parquet(str(pf)).filter(pl.col("request_id").is_in(pseudo["request_id"].to_list()))
             .with_columns(pl.col("request_id").cast(pl.String)).collect())
    tgt = load_targets(pseudo)  # бинарный ftm-таргет (проверено: positives в тысячи)
    tx = (tgt.with_columns(pl.col("request_id").cast(pl.String)).explode("target_items")
          .select("request_id", pl.col("target_items").cast(pl.Int64).alias("item_id"))
          .with_columns(pl.lit(1).alias("label")).unique(subset=["request_id", "item_id"]))
    feats = feats.with_columns(pl.col("item_id").cast(pl.Int64))
    print(f"targets: {tgt.height:,} req, {tgt['target_items'].list.len().sum():,} pairs; "
          f"feats request_id dtype={feats.schema['request_id']}, tgt dtype={tgt.schema['request_id']}", flush=True)
    n_rid = (feats.select("request_id").unique()
             .join(tx.select("request_id").unique(), on="request_id", how="inner").height)
    print(f"пересечение по request_id: {n_rid:,}", flush=True)
    feats = feats.join(tx, on=["request_id", "item_id"], how="left") \
                 .with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    print(f"positives: {(feats['label'] >= 1).sum():,} (ftm: {(feats['label'] == 2).sum():,}) / {feats.height:,}", flush=True)
    ordered = pseudo.sort("anchor_view_offset_us", descending=False)["request_id"].to_list()
    val_ids = set(ordered[:int(len(ordered) * CFG["val_frac"])])
    isv = feats["request_id"].is_in(list(val_ids))
    tr, va = feats.filter(~isv), feats.filter(isv)
    c = CFG["catboost"]
    model = CatBoostRanker(iterations=c["iterations"], learning_rate=c["learning_rate"], depth=c["depth"],
                           loss_function=c["loss"], eval_metric="NDCG:top=10", random_seed=CFG["seed"],
                           verbose=50, early_stopping_rounds=c["early_stopping_rounds"])
    model.fit(Pool(tr.select(FEATURE_COLS).to_pandas(), tr["label"].to_numpy(),
                   group_id=tr["request_id"].to_numpy(), cat_features=["source"]),
              eval_set=Pool(va.select(FEATURE_COLS).to_pandas(), va["label"].to_numpy(),
                            group_id=va["request_id"].to_numpy(), cat_features=["source"]))
    va = va.with_columns(pl.lit(model.predict(va.select(FEATURE_COLS).to_pandas())).alias("score"))
    preds = va.sort(["request_id", "score"], descending=[False, True]).group_by("request_id", maintain_order=True) \
              .agg(pl.col("item_id").alias("item_ids"))
    print(f"NDCG@10 val: {evaluate(preds, load_targets(pseudo), k=10):.4f}", flush=True)
    model.save_model(str(model_path))
    print(f"model -> {model_path}")


def stage_submit():
    from catboost import CatBoostRanker
    SUB.mkdir(exist_ok=True)
    requests = load_requests()
    ftmp = ART / "user_ftm.parquet"
    if not ftmp.exists():
        (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type"])
         .filter(pl.col("event_type") == "first_text_message")
         .select(["user_id", "item_id"]).sink_parquet(str(ftmp)))
    ftm = pl.read_parquet(str(ftmp)).unique()
    model = CatBoostRanker(); model.load_model(str(ART / "ranker.cbm"))
    feats = pl.scan_parquet(str(ART / "features.parquet"))
    ids = requests["request_id"].to_list()
    B = CFG["batch_candidates"]
    parts = ART / "sub_parts"; parts.mkdir(exist_ok=True)
    for bi, i in enumerate(range(0, len(ids), B)):
        br = ids[i:i + B]
        df = (feats.filter(pl.col("request_id").is_in(br)).collect()
              .join(requests.select(["request_id", "user_id"]), on="request_id", how="left"))
        if df.height == 0:
            continue
        df = df.with_columns(pl.lit(model.predict(df.select(FEATURE_COLS).to_pandas())).alias("score"))
        df = df.join(ftm, on=["user_id", "item_id"], how="anti")
        df.sort(["request_id", "score"], descending=[False, True]).group_by("request_id", maintain_order=True) \
          .agg(pl.col("item_id").head(CFG["top_k"]).alias("item_ids")).write_parquet(parts / f"p{bi:04d}.parquet")
    allp = pl.scan_parquet(str(parts / "*.parquet"))
    main_ids = set(pl.read_parquet(str(REQUESTS))["request_id"].to_list())
    for name, mask in [("answer.csv", pl.col("request_id").is_in(list(main_ids))),
                       ("answer_extra.csv", pl.col("request_id").is_in(ids))]:
        (allp.filter(mask).select(["request_id", pl.col("item_ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids")])
         .collect().sort("request_id").write_csv(str(SUB / name)))
        print(f"saved {SUB / name}", flush=True)
