# Avito Bootcamp: i2i рекомендательная система

## Задача
Построить item-to-item рекомендацию: для каждого запроса (`anchor_item_id` — объявление, которое смотрит пользователь) выдать до 10 наиболее релевантных `item_id`, отсортированных по убыванию релевантности.

Ограничения выдачи (из регламента):
- только активные объявления из каталога
- та же `microcat_id` и `region_id`, что у anchor
- anchor не входит в выдачу
- объявления, по которым пользователь уже писал `first_text_message` в пределах выданной истории, исключаются

## Данные
Датасет лежит в `public_dataset/`:
- `catalog.parquet` — каталог (18.7M объявлений, 27 микрокатегорий, 86 регионов)
- `history.parquet` — 103M событий 2.24M пользователей (view / favorite / first_text_message)
- `requests.parquet` — 31K запросов для проверки на Stepik
- `requests_extra.parquet` — 539K запросов (включает requests) для answer_extra.csv

Особенность времени: `event_time_offset_us` и `anchor_view_offset_us` — микросекунды относительно момента сбора, **отрицательные**. Чем меньше offset, тем событие позже.

## Подход
Двухстадийный пайплайн:

```
1. Co-visitation (build_covisitation.py)
   История разбивается на сессии (разрыв > 30 мин между событиями одного юзера = новая сессия).
   Внутри сессии пары (item_a, item_b) взвешиваются по типу события:
   view=1.0, favorite=5.0, first_text_message=10.0.
   Матрица нормализуется cosine. На выходе — топ-K соседей для каждого item.

2. Кандидатогенерация (generate_candidates.py)
   Для anchor берём топ-100 соседей из co-visitation.
   Если соседей мало — добиваем популярными айтемами той же microcat+region из каталога.
   Фильтры: та же microcat+region по каталогу, не anchor, нет first_text_message от юзера.

3. Фичи (features.py)
   Только сигналы строго до anchor_view_offset_us (антилик):
   - co-visitation score и rank кандидата относительно anchor
   - популярность кандидата (views, favorites, messages) до момента запроса
   - пересечение с историей пользователя
   - совпадение location_id

4. Ранкер (train_ranker.py)
   CatBoost (rank objective), таргет — first_text_message в первые 24ч после anchor.

5. Submission (make_submission.py)
   Топ-10 из ранкера → answer.csv и answer_extra.csv.
```

## Валидация
Честная офлайн-валидация без ликей (`src/validation.py`):
- таргет запроса — айтемы с `first_text_message` в первые 24ч после `anchor_view_offset_us`, валидные по фильтрам выдачи
- все фичи считаются строго до момента anchor
- метрики:
  - **NDCG@10** — основная, на подмножестве запросов с хотя бы одним валидным таргетом
  - **Recall@100** — sanity check кандидатогенерации

## Запуск

Все стадии собраны в одном файле `all_in_one.py` (пока не разнесён по модулям):
```bash
python all_in_one.py eda            # EDA: формы, события, время, потолок по таргетам
python all_in_one.py diag           # диагностика Recall@100 (потолок, per-request, цена фильтра, бейзлайн)
python all_in_one.py covisitation   # co-visitation матрицы (session/day, симметричные пары, tau-decay)
python all_in_one.py candidates     # кандидатогенерация
python all_in_one.py features       # фичи (строго до anchor)
python all_in_one.py train --split time   # CatBoost + NDCG@10 (random или time split)
python all_in_one.py submit         # answer.csv + answer_extra.csv
python all_in_one.py all            # весь пайплайн
```

Разнесённый по модулям вариант:
```bash
pip install -r requirements.txt
python -m src.build_covisitation
python -m src.generate_candidates
python -m src.features
python -m src.train_ranker
python -m src.make_submission
```

## Прод
- Оффлайн-пересчёт co-visitation и переобучение ранкера — по расписанию (сутки).
- Инференс: для запроса достаём топ-100 кандидатов из co-visitation (precomputed), прогоняем через ранкер, отдаём топ-10.
- Ограничение по latency: кандидатогенерация O(1) (хеш-таблица item → соседи), ранжирование 100 пар — единицы мс.

## Результаты
- v0 (popular baseline): NDCG@10 = TBD
- v1 (co-visitation): NDCG@10 = TBD

---

# Решение (i2i → ранкер)

Пайплайн в `submission/pipeline.ipynb` (запуск — Run All, зависимости в `submission/requirements.txt`, данные в `public_dataset/`):

1. **Co-visitation матрица** (`artifacts/covisitation.parquet`): пары событий одного юзера (k=1..2, обе стороны), вес `max(w_view=1, w_fav=5, w_ftm=10) × exp(−gap/τ)`, cosine-нормировка, топ-200 соседей на anchor-item; окна session(30 мин)/day(24 ч). Считается чанками по 100K юзеров, чтобы не падать по памяти.
2. **Кандидаты** (топ-100 на запрос, каналы по приоритету): cov-соседи anchor → 2-hop от последних 20 айтемов юзера до anchor → сами айтемы истории → топ популярных в сегменте. Фильтры: активный каталог, тот же microcat+region, не anchor.
3. **Фичи** строго до anchor: cov-скоры/ранг/канал, популярность на момент anchor (почасовые бакеты), user_viewed/user_faved, same_location.
4. **Ранкер**: CatBoost (YetiRank), обучен на псевдо-запросах из истории (2M view-anchor'ов, time split 80/20) — на реальных requests наблюдаемых таргетов мало. Таргет: ftm в 24ч после anchor.
5. **Submit**: скорим кандидатов, исключаем прошлые ftm юзера, топ-10 → `submissions/answer.csv` + `answer_extra.csv`.

## Валидация
- Направление времени проверено эмпирически (гистограмма ftm вокруг anchor: spike на gap ∈ [-1,0) ⇒ меньше offset = позже).
- Псевдо-val из истории (time split): NDCG@10 ранкера ≈ 0.39 (завышено, т.к. матрица на псевдо содержит «будущее»), Recall@100 каналов ≈ 0.64 (oracle UNION); на Stepik ожидается ~0.15–0.17.
- Метрики считаются по формулам регламента: NDCG@10 per-query mean (IDCG = min(10,|R_q|)), Recall@100 per-query mean.

## Воспроизводимость
Фиксированный seed=42, все артефакты кэшируются в `artifacts/`; повторный запуск даёт тот же `answer.csv`.

## Прод
Офлайн-пакетно: матрица/user_recent/статистики. Онлайн: готовые списки каналов + свежие действия → фильтры → топ-100 → CatBoost → топ-10 → повторная проверка активности и past-ftm. Cold start — популярное в сегменте. Мониторинг: доля коротких выдач, покрытие каналов, PSI фичей, A/B по first_text_message.
