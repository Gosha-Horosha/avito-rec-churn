# Avito i2i-рекомендации: устройство решения

Цель: для запроса `(user_id, anchor_item_id, anchor_view_offset_us)` вернуть до 10 `item_id` из той же
`microcat_id`+`region_id`, исключая anchor и объявления с прошлым first_text_message юзера.
Метрика: NDCG@10 по таргету (ftm в первые 24ч после anchor), бонус Recall@100.

## Время и таргет

`event_time_offset_us < 0`, сбор = 0, **меньше offset = позже** (проверено: ftm вокруг anchor имеют spike при
`event_off − anchor_off ∈ [-1,0)ч`). Инварианты:
- фичи и история — строго до anchor: `event_off > anchor_off`;
- таргет — `event_off < anchor_off` и `anchor_off − event_off ≤ 86400e6` мкс, event_type = first_text_message;
- таргет валиден только если item в каталоге, `t.microcat == a.microcat`, `t.region == a.region`, `item != anchor`.

## ID и dtype (проверено по падениям)

- `request_id` в requests — String (`r_...`); у псевдо-запросов делаем `int_range().cast(pl.String)`, иначе join с артефактами молча даёт 0 совпадений.
- `item_id` — Int64 везде (кастим обе стороны перед join пар).
- `user_id` — Int64. Join'ы только через `.lazy()` у LazyFrame-стороны; `sink_parquet` только после `.lazy()`.

## Матрица co-visitation (`stage_cov`)

Зачем: таргет — «написал после просмотра», а прямых пар (anchor→цель) мало (покрытие 0.09 на случайных anchor'ах,
проверено по сырым парам до top-K). Сила в 2-hop: соседи того, что юзер смотрел до anchor (покрытие 0.48).

Как строим (чанками по 100K юзеров, чтобы не OOM на 103M строк; пары агрегируем на диск):
1. события фильтруем по каталогу (только активные item), вес события `w = {view:1, favorite:5, ftm:10}`;
2. сортируем по (user, offset) и берём пары (i, i+k), k=1..2 — окно «сессии»; обе стороны (симметрия: направление
   внутри пары не важно для похожести);
3. вес пары `max(w_a, w_b)`, нормируем на `log(1+pop_b)` (популярность соседа, иначе популярное доминирует);
4. финал стримингом: decay `exp(−gap/τ)` в окнах session (gap≤30мин, τ=15мин) и day (gap≤24ч, τ=6ч),
   cosine-нормировка на `sqrt(pop_a·pop_b)`, топ-200 соседей на каждый anchor-item → `covisitation.parquet`
   (`item_id, neighbor_id, score, window`).

Матрица симметричная по построению, поэтому направление времени на неё не влияет.

## Кандидаты (`stage_candidates`) — 5 каналов + RRF, топ-512

На batch из 25K запросов, для каждого канал свой rank по скору внутри запроса, RRF = `Σ 1/(60+rank)`, финальный
rank по сумме RRF, топ-`n_candidates`:
- `cov`: соседи anchor из матрицы (score = max(session, day));
- `2hop`: соседи `u_item` из user_recent (последние 20 айтемов юзера до anchor), агрегируем score по паре;
- `hist`: сами `u_item` (revisit — 20.7% таргетов юзер уже видел/фавил до anchor);
- `pop`: топ-512 по `pop` внутри (microcat, region);
- `loc`: топ-100 по `pop` внутри (microcat, region, **location_id**) — 83.5% таргетов в той же location, что anchor.

Фильтры каналов: item в каталоге, сегмент совпадает с anchor, `item != anchor`.

## Фичи (`stage_features`), строго до anchor

`cov_score, cs, cd, rrf, source(cat), pop_at_anchor, n_events_at_anchor, user_viewed, user_faved, same_location`.
- `pop_at_anchor/n_events_at_anchor` — из почасовых бакетов `item_time_stats` (cum_sum по bucket ≤ bucket(anchor)) —
  популярность на момент anchor, без ликажа;
- `user_viewed/user_faved` — из `hist_req` событий юзера с `event_off > anchor_off`;
- `same_location` — location_id кандидата == location_id anchor.

## Обучение (`stage_train`)

Псевдо-запросы из истории (2M случайных view как anchor; на реальных requests наблюдаемых таргетов единицы).
Labels graded: 2 = ftm-цель, 1 = любое другое действие в 24ч после anchor (больше позитива, aux-сигнал).
CatBoost YetiRank, cat_features=["source"], time split (val = последние 20% по offset), subsample 400K запросов.
Метрика: NDCG@10 на бинарном таргете (per-query mean, IDCG = min(10, |R_q|)).

## Submit (`stage_submit`)

Скорим `features.parquet` реальных запросов моделью, `anti`-join с `user_ftm` (прошлые контакты), топ-10 по score →
`answer.csv` (только id из requests) и `answer_extra.csv` (все 539K).

## Проверки (что валидируем)

1. Smoke (быстро, 50K anchor'ов за последние 6ч): доля запросов с таргетом ~10%, Recall@100 каналов ~0.29 vs
   pop-бейзлайн ~0.11, NDCG@10 каналов > pop-бейзлайна.
2. В train: `positives` — тысячи (при 400K псевдо ~14K), иначе лейблы не стыкуются (проверка: пересечение
   request_id и парное попадание таргетов в кандидаты).
3. Направление времени: гистограмма `event_off − anchor_off` для ftm (spike на [-1,0)).
4. Submit: 31 038 строк в answer.csv, 10 id на строку (кроме редких), все id валидны/в каталоге/в сегменте/не anchor/без past ftm.

## Запуск

```bash
cd solution && pip install -r ../requirements.txt && python run.py all
```
Конфиг: `config.yaml`. Артефакты кэшируются в `../artifacts/`.

## Прод (на уровне этого решения)

Офлайн-пакетно (раз в час): cov-матрица, user_recent, item_time_stats, seg/loc топы. Онлайн на запрос: каналы →
RRF → топ-512 → CatBoost → топ-10 → повторная проверка активности и past-ftm (замена снятых). Cold start: pop/loc.
Мониторинг: доля коротких выдач, покрытие каналов, PSI фичей, A/B по first_text_message.
