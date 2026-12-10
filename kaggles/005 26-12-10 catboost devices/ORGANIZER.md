# Настройка Kaggle: Предупредить поломку

Синтетические данные. Публиковать только `train.csv`, `test.csv`, `sample_submission.csv` и содержание `README.md` в Overview. Не публиковать `private_test_answers.csv` и генератор.

- Тип: Community Competition, tabular prediction.
- Цель: `failure_next_week`.
- Метрика: **ROC AUC** (больше лучше).
- Submission: `record_id,failure_next_week`, вероятность класса 1.
- Solution file: `private_test_answers.csv` с `record_id,failure_next_week,Usage`.
- Разбиение: 4560 строк от 570 устройств в train, 1520 строк от 190 других устройств в test. Public/Private примерно поровну.
- Перед публикацией загрузить solution file как ответ, не как публичный датасет. Проверить пробную отправку.

Генератор: `python generate_dataset.py`. Вероятность зависит от числовых датчиков, модели, текста, взаимодействий и скрытого эффекта устройства. Метка случайно выбирается по вероятности. Повторные записи устройства требуют групповой валидации.
