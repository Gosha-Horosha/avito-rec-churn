"""
Стадия 1: co-visitation матрица (i2i похожести) по history.parquet.

TODO:
- прочитать историю, взвесить события по EVENT_WEIGHTS
- собрать пары (item_a, item_b) внутри сессий одного пользователя
  (учитывать близость по времени)
- нормализовать (cosine), сохранить в data/covisitation.parquet
- НЕ использовать события позже anchor_view_offset_us на валидации (лики!)
"""
