# Заметки по задаче Avito i2i

## Данные
- catalog: 18.7M айтемов, 27 микрокатегорий, 86 регионов
- history: 103M событий, 2.24M юзеров (view 91%, favorite 7%, ftm 1.7%)
- requests: 31K запросов, requests_extra: 539K
- offset отрицательный: меньше offset = событие позже

## Таргет
first_text_message в первые 24ч после anchor, валидный если та же microcat+region что у anchor

## План
- [x] День 1: co-visitation по сессиям
- [x] День 2: кандидатогенерация + Recall@100
- [x] День 3: фичи + ранкер CatBoost
- [x] День 4: submission (скелеты, прогнано на 31K)

## Метрики
- NDCG@10 на запросах с валидным таргетом (887 из 31K)
- Recall@100 кандидатогенерации

## Запуск по стадиям (память ~13 ГБ, всё батчами, лишние колонки не грузим)
```bash
python -m src.build_covisitation        # готово
python -m src.generate_candidates        # готово
python -m src.features                   # все 570K запросов, ~57 батчей (или --main-only для 31K)
python -m src.eval_candidates            # Recall@100
python -m src.train_ranker               # CatBoost + NDCG@10 на валидации
python -m src.make_submission            # answer.csv + answer_extra.csv
# смоук любого шага: --limit 2000; батчи: --start 10 --end 12; только склейка: --merge-only
```

## Идеи
- улучшить Recall@100 (сейчас 0.369): больше соседей в cov, доп. каналы (похожие по каталогу)
- ранкер: больше фичей, тюнинг глубины

## Результаты
- Recall@100 = 0.3691 (887 запросов с валидным таргетом из 31K)
- NDCG@10 (val, 6.2K запросов) = 0.2683

