from pathlib import Path

# Исходные данные лежат в public_dataset/ (архив задания распакован туда)
DATA_DIR = Path("public_dataset")
CATALOG = DATA_DIR / "catalog.parquet"
HISTORY = DATA_DIR / "history.parquet"
REQUESTS = DATA_DIR / "requests.parquet"
REQUESTS_EXTRA = DATA_DIR / "requests_extra.parquet"

# Артефакты пайплайна (не коммитим)
ARTIFACTS_DIR = Path("artifacts")
COVISITATION = ARTIFACTS_DIR / "covisitation.parquet"
CANDIDATES = ARTIFACTS_DIR / "candidates.parquet"
FEATURES = ARTIFACTS_DIR / "features.parquet"
RANKER_MODEL = ARTIFACTS_DIR / "ranker.cbm"

# промежуточные артефакты (память не грузим, только сканируем с диска)
HIST_REQ = ARTIFACTS_DIR / "hist_req.parquet"          # история только юзеров из запросов, 4 колонки
ITEM_TIME_STATS = ARTIFACTS_DIR / "item_time_stats.parquet"  # (item_id, bucket) -> pop_cum, n_cum
USER_FTM = ARTIFACTS_DIR / "user_ftm.parquet"            # (user_id, item_id) где был first_text_message

SUBMISSIONS_DIR = Path("submissions")

# веса типов событий для co-visitation
EVENT_WEIGHTS = {
    "view": 1.0,
    "favorite": 5.0,
    "first_text_message": 10.0,
}

N_CANDIDATES = 100
TOP_K = 10

# --- время ---
# offset = t - C (момент события минус момент сбора), поэтому отрицательный.
# Чем МЕНЬШЕ offset, тем ПОЗЖЕ событие.
DAY_US = 24 * 3600 * 1_000_000

# co-visitation: две матрицы с разным временным окном пар
SESSION_GAP_US = 30 * 60 * 1_000_000   # сессионная матрица: пары с разрывом <= 30 мин
PAIR_WINDOW_US = DAY_US                  # вторая матрица: пары с разрывом <= 24ч
PAIR_SKIP = 2                             # пары (i, i+1) и (i, i+2) внутри окна
TOPK_NEIGHBORS = 200                      # сколько соседей храним на айтем в каждой матрице
COVISITATION_WINDOW = ARTIFACTS_DIR / "covisitation.parquet"  # item_id, neighbor_id, score, window
ITEM_POPULARITY = ARTIFACTS_DIR / "item_popularity.parquet"    # item_id, pop

# --- валидация ---
# событие "до запроса" (раньше anchor) <=> event_time_offset_us <= anchor_view_offset_us
# таргет: first_text_message после anchor в первые 24ч <=>
#   anchor_view_offset_us - event_time_offset_us в (0, 24ч]
TARGET_WINDOW_US = DAY_US
