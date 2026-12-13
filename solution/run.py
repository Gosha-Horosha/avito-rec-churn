"""Единая точка запуска: python run.py [cov|candidates|features|train|submit|all]"""
import argparse
import pipeline as P

STAGES = {
    "cov": lambda: P.stage_cov(),
    "candidates": lambda: (P.stage_candidates(), P.stage_features(P.load_requests(), P.ART / "candidates.parquet", P.ART / "features.parquet")),
    "features": lambda: P.stage_features(P.load_requests(), P.ART / "candidates.parquet", P.ART / "features.parquet"),
    "train": P.stage_train,
    "submit": P.stage_submit,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["all"], default="all")
    a = ap.parse_args()
    if a.stage == "all":
        for s in ["cov", "candidates", "train", "submit"]:
            print(f"=== {s} ===", flush=True)
            STAGES[s]()
    else:
        STAGES[a.stage]()
