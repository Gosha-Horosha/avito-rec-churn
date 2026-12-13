# Решение: i2i-кандидаты (RRF, 5 каналов) + CatBoost ranker

Запуск из `solution/`:
    pip install -r ../requirements.txt   # polars, catboost, pyyaml
    python run.py all                     # cov -> candidates -> features -> train -> submit

Воспроизводимость: все гиперпараметры в `config.yaml`, сид фиксирован, артефакты кэшируются в `../artifacts/`.
Направление времени: меньше offset = позже; таргет = ftm в 24ч после anchor.
Выход: `../submissions/answer.csv` (31 038 запросов) и `answer_extra.csv`.
