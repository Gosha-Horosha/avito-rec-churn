"""
Стадия 2: кандидаты для каждого запроса из requests.parquet.

TODO:
- для anchor_item_id взять топ-N_CANDIDATES соседей из covisitation
- если соседей мало — добить популярными айтемами той же микрокатегории+региона
- фильтры: та же microcat_id и region_id (по каталогу!), исключить anchor,
  исключить айтемы с first_text_message от этого пользователя
- сохранить data/candidates.parquet (request_id, item_id)
"""
