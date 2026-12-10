# Настройка Kaggle: Доставка под нагрузкой

Синтетические данные. Участникам выдавать только `train.csv`, `test.csv`, `sample_submission.csv` и текст `README.md` (или вставить его в Overview). Не выдавать `private_test_answers.csv` и `generate_dataset.py`.

- Тип: Community Competition, tabular prediction.
- Цель: `delivery_minutes`.
- Метрика: **Mean Absolute Error** (меньше лучше).
- Submission: `order_id,delivery_minutes`.
- Solution file: `private_test_answers.csv` с `order_id,delivery_minutes,Usage`.
- Разбиение: 4002 обучающих заказа из ранних дней и 1598 скрытых из поздних. Public/Private назначены независимо и примерно поровну.
- Перед публикацией загрузить solution file как ответ, а не как публичный датасет. Проверить пробную отправку.

Генератор: `python generate_dataset.py`. Прогноз складывается из расстояния, остановок, трафика, веса, категорий, текста, взаимодействий и умеренного шума. ID не участвует в формуле. Сдвиг по времени делает случайную валидацию слишком оптимистичной как учебный выбор.
