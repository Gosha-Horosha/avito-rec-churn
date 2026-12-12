"""Sanity check кандидатогенерации: Recall@100 на requests (31K)."""
import polars as pl

from .config import CANDIDATES, REQUESTS
from .validation import load_targets, recall_at_k


def main():
    requests = pl.read_parquet(REQUESTS)
    print(f"requests: {requests.height:,}", flush=True)

    print("loading targets...", flush=True)
    targets = load_targets(requests)
    print(f"requests with >=1 valid target: {targets.height:,}", flush=True)

    print("scanning candidates...", flush=True)
    cand = pl.scan_parquet(CANDIDATES)
    r100 = recall_at_k(cand, targets, k=100)
    print(f"Recall@100 = {r100:.4f}")


if __name__ == "__main__":
    main()
