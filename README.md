# Avito Bootcamp: i2i рекомендательная система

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
