# Avito DS Bootcamp — рекомендации похожих объявлений (i2i)

Задача: для каждого запроса `(user_id, anchor_item_id, anchor_view_offset_us)` из `requests.parquet`
вывести **до 10 item_id** — объявлений из той же `microcat_id` + `region_id`, что и anchor, исключая сам anchor
и объявления, по которым покупатель уже писал. Метрика: **NDCG@10** по таргету
(first_text_message в первые 24 часа после anchor) + бонус **Recall@100** кандидатогенерации.

## Семантика времени (важно, проверено эмпирически)

`event_time_offset_us` отрицательный, сбор = 0, и **меньше offset = позже** (проверено гистограммой ftm вокруг anchor:
spike при `gap ∈ [-1, 0)`). Поэтому:
- «до anchor» (все фичи) ⇔ `event_off > anchor_off`
- таргет (ftm после anchor в пределах 24ч) ⇔ `event_off < anchor_off` и `anchor_off − event_off ≤ 24ч`

## Запуск (все stages одной командой, кэшятся)

```bash
cd solution
pip install -r ../requirements.txt        # polars, catboost, pyyaml
python run.py all                         # cov → candidates → features → train → submit
# или по стадиям: python run.py cov | candidates | features | train | submit
```

Все гиперпараметры — в `config.yaml` (сид фиксирован = 42). Артефакты — в `../artifacts/`.
Выход: `../submissions/answer.csv` (31 038 запросов, Stepik) и `answer_extra.csv` (539 098).

## Пайплайн по шагам

1. **`stage_cov`** — co-visitation матрица по всей истории чанками по 100K юзеров (пары на диск, финальный
   group_by стримингом): пары событий одного юзера с разрывом ≤ окна, вес `max(w_view=1, w_fav=5, w_ftm=10) × exp(−gap/τ)`,
   симметричные пары, cosine-нормировка, топ-200 соседей на anchor-айтем, окна session(30мин)/day(24ч).
2. **`stage_candidates`** — 5 каналов на запрос, объединение через **RRF** (`1/(60+rank)`), топ-`n_candidates=512`:
   `cov` (соседи anchor), `2hop` (соседи последних 20 айтемов юзера до anchor), `hist` (сами айтемы истории),
   `pop` (топ популярных в сегменте microcat+region), `loc` (топ популярных в той же `location_id` —
   по данным топ-решений, 83.5% таргетов в той же локации, что anchor).
   Фильтры: активный каталог, тот же сегмент, не anchor.
3. **`stage_features`** — фичи пары (request, candidate) **строго до anchor**: cov-скоры, rrf, source,
   `pop_at_anchor`/`n_events_at_anchor` (кумулятивная популярность до часа anchor), `user_viewed`/`user_faved`,
   `same_location`.
4. **`stage_train`** — обучение CatBoost (YetiRank) на **псевдо-запросах из истории** (2M случайных view как anchor;
   на реальных requests наблюдаемых таргетов мало). Graded labels: 2 = ftm-цель, 1 = любое действие за 24ч после anchor
   (aux-task, как у топ-решений). Time split: val = последние 20% по времени. Метрика: NDCG@10 на бинарном таргете.
5. **`stage_submit`** — скорим кандидатов реальных запросов, исключаем прошлые ftm юзера, берём топ-10 → `answer.csv`.

## Валидация

- Offline: псевдо-val (time split) + smoke-чек на срезе «последние 6ч» (как реальные requests): Recall@100 каналов
  ~0.29 vs pop-бейзлайн 0.11.
- Наш локальный NDCG завышен относительно Stepik (частично из-за того, что cov-матрица на псевдо содержит «будущее»);
  по опыту reference-решений (0.167–0.187 на Stepik при локальных 0.17–0.22) наш ожидаемый скор — около **0.15–0.17**.

## Что взято из топовых решений (Stepik ~0.167–0.187)

- пул кандидатов до 500–512 (у них Recall@500 = 0.68, Recall@100 = 0.57) → у нас 512
- RRF-объединение каналов вместо жёстких приоритетов
- aux-таргет «любое действие за 24ч» naast ftm
- location-level канал (83.5% целей в той же location)
- валидация дневными срезами / «последние 6ч» вместо случайных anchor'ов
- их EDA: ~40% таргетов — новые объявления без событий (потолок Recall ≈ 0.59), 33% запросов — юзеры без истории
  в сегменте (у нас pop-fallback)

## Как в проде (на нашем уровне)

- **Офлайн (пакетно, раз в час/день):** пересчёт cov-матрицы, user_recent, item_time_stats, seg/loc топов →
  артефакты в хранилище (у нас `artifacts/`).
- **Онлайн (на запрос):** взять готовые топ-списки каналов, добавить свежие действия юзера, фильтры
  (активность, сегмент, past ftm), RRF → топ-512, скоринг CatBoost → топ-10, повторная проверка доступности
  (замена снятых следующими по скору).
- **Cold start:** новый юзер → pop/loc канал; новый anchor → nl (nearline) вариант матрицы.
- **Мониторинг:** доля пустых/коротких выдач, покрытие каналов, PSI фичей, A/B по first_text_message.
