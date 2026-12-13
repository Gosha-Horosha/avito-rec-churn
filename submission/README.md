# Решение — Avito i2i рекомендации

Two-stage: co-visitation матрица → 4 канала кандидатов (cov/2hop/hist/pop, топ-100) → фичи строго до anchor → CatBoost (YetiRank) → топ-10.

## Запуск
```bash
pip install -r requirements.txt
# открыть pipeline.ipynb и выполнить все клетки (Run All)
# данные лежат в ../public_dataset (catalog/history/requests/requests_extra.parquet)
```

Выход: `../submissions/answer.csv` (31 038 запросов, для Stepik) и `answer_extra.csv`.

## Ключевые моменты
- Меньше `event_time_offset_us` = позже; таргет = ftm в 24ч после anchor (`event_off < anchor_off`).
- Все фичи строго до anchor (`event_off > anchor_off`) — без ликажа.
- Обучение ранкера — на псевдо-запросах из истории (на реальных requests наблюдаемых таргетов мало).
- Локально на val: NDCG@10 ≈ 0.39 (псевдо-val), Recall@100 каналов ≈ 0.64 (oracle UNION).
