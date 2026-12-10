from pathlib import Path

DATA_DIR = Path("data")
CATALOG = DATA_DIR / "catalog.parquet"
HISTORY = DATA_DIR / "history.parquet"
REQUESTS = DATA_DIR / "requests.parquet"

SUBMISSIONS_DIR = Path("submissions")

# веса типов событий для co-visitation
EVENT_WEIGHTS = {
    "view": 1.0,
    "favorite": 5.0,
    "first_text_message": 10.0,
}

N_CANDIDATES = 100
TOP_K = 10
