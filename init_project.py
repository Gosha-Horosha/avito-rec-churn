import os
from pathlib import Path

FILES = {
    ".gitignore": """data/
submissions/
__pycache__/
*.pyc
.ipynb_checkpoints/
.env
""",
    "requirements.txt": """pandas
polars
pyarrow
catboost
scikit-learn
jupyter
""",
    "README.md": """# Avito Bootcamp: i2i рекомендательная система

## Данные
Скачать архив с заданием и распаковать в `data/`:
- catalog.parquet — каталог объявлений
- history.parquet — история событий
- requests.parquet — тестовые запросы

## Пайплайн
1. `src/build_covisitation.py` — i2i матрица по истории
2. `src/generate_candidates.py` — кандидаты для запросов
3. `src/features.py` — фичи для ранжирования
4. `src/train_ranker.py` — обучение CatBoost + валидация NDCG@10
5. `src/make_submission.py` — answer.csv

## Заметки/результаты
- v0: популярностный baseline — NDCG@10 = ?
""",
    "src/config.py": """from pathlib import Path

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
""",
    "src/__init__.py": "",
    "src/build_covisitation.py": '''"""
Стадия 1: co-visitation матрица (i2i похожести) по history.parquet.

TODO:
- прочитать историю, взвесить события по EVENT_WEIGHTS
- собрать пары (item_a, item_b) внутри сессий одного пользователя
  (учитывать близость по времени)
- нормализовать (cosine), сохранить в data/covisitation.parquet
- НЕ использовать события позже anchor_view_offset_us на валидации (лики!)
"""
''',
    "src/generate_candidates.py": '''"""
Стадия 2: кандидаты для каждого запроса из requests.parquet.

TODO:
- для anchor_item_id взять топ-N_CANDIDATES соседей из covisitation
- если соседей мало — добить популярными айтемами той же микрокатегории+региона
- фильтры: та же microcat_id и region_id (по каталогу!), исключить anchor,
  исключить айтемы с first_text_message от этого пользователя
- сохранить data/candidates.parquet (request_id, item_id)
"""
''',
    "src/features.py": '''"""
Стадия 3: фичи для ранжирования пары (anchor, candidate).

Важно: только фичи, рассчитуемые на момент anchor_view_offset_us.
TODO:
- похожесть из covisitation (score, rank)
- популярность кандидата с временным окном до момента запроса
- статистики кандидата (n_views, n_favorites, n_messages)
- пересечение истории пользователя с кандидатом
- совпадение location_id, близость региона
"""
''',
    "src/train_ranker.py": '''"""
Стадия 4: обучение ранжера + честная валидация.

TODO:
- построить валидационный сплит: таргет = first_text_message в первые 24ч
  после момента запроса (только для локальной оценки, не как фича!)
- обучить CatBoost, метрика NDCG@10
- посчитать Recall@100 кандидатогенерации
"""
''',
    "src/make_submission.py": '''"""
Стадия 5: итоговый answer.csv.

Формат: request_id,item_ids — 10 уникальных item_id через пробел,
по убыванию релевантности. Проверить все фильтры перед записью!
"""
''',
    "notebooks/.gitkeep": "",
}

for path, content in FILES.items():
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"created {path}")

os.makedirs("data", exist_ok=True)
os.makedirs("submissions", exist_ok=True)
print("done")