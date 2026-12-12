"""Build a tour-ready CatBoost reference notebook."""

from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
CELLS = []


def md(source):
    CELLS.append(nbf.v4.new_markdown_cell(source.strip()))


def code(source):
    CELLS.append(nbf.v4.new_code_cell(source.strip()))


md("""
# CatBoost: шпаргалка для тура

**Порядок:** импорт и быстрый старт → данные и честная проверка → случайный поиск без Pipeline → тот же маршрут с Pipeline → справочник параметров → список проверок перед отправкой.

Пример ниже решает задачу **регрессии цены автомобиля** из `kaggles/002 26-12-04`. Метрика — **MAE**: меньше лучше. В ноутбуке показан полный путь до `submission.csv`; на туре достаточно поменять путь, названия колонок и метрику.

> `StratifiedKFold` создан для классов. Для регрессии мы временно разбиваем известные цены на интервалы и стратифицируем **только разбиение**. Модель всё равно учится предсказывать исходную непрерывную цену. Если есть время или повторные объекты, выбирайте временное или групповое разбиение вместо этого шаблона.
""")

md("""
## 0. Импорт и базовый CatBoost за 20 секунд

```python
from catboost import CatBoostRegressor, CatBoostClassifier, Pool

# Регрессия: predict возвращает число.
reg = CatBoostRegressor(
    loss_function="RMSE", eval_metric="MAE",
    iterations=600, learning_rate=0.05, depth=6,
    random_seed=42, verbose=False,
)
reg.fit(X_train, y_train, cat_features=cat_cols)
pred = reg.predict(X_valid)

# Бинарная классификация: для ROC AUC нужны вероятности класса 1.
clf = CatBoostClassifier(
    loss_function="Logloss", eval_metric="AUC",
    iterations=600, learning_rate=0.05, depth=6,
    random_seed=42, verbose=False,
)
clf.fit(X_train, y_train, cat_features=cat_cols)
proba = clf.predict_proba(X_valid)[:, 1]
```

`Pool(X, y, cat_features=cat_cols)` удобен, когда надо явно сохранить типы колонок. Для простого `DataFrame` можно передать `cat_features` в `fit`, как в примере. **Числовые** пропуски CatBoost умеет обрабатывать сам; пропуски в категориальных колонках ниже превращаем в строковую метку.
""")

md("""
## 1. Сначала схема задачи, затем код

| Шаг | Что делаем | Зачем |
| --- | --- | --- |
| 1 | Читаем `train`, `test`, `sample_submission` | Видим целевую колонку, ID, формат ответа |
| 2 | Удаляем ID из признаков; приводим типы одинаково | Избегаем бессмысленного ID и ошибок типов |
| 3 | Оставляем внешний validation | Получаем оценку после подбора параметров |
| 4 | Настраиваем параметры только внутри оставшегося train | Внешний validation не влияет на выбор |
| 5 | Обучаем финальную модель на всём размеченном train | Используем доступные ответы после выбора |
| 6 | Сохраняем ответ в формате образца | Не теряем порядок и ID строк |

**В этом примере** у машин нет заданного временного порядка или повторных измерений одной сущности. Для соревнования с будущими датами либо группами схема из пункта 3 должна быть другой.
""")

code("""
# Общие импорты для двух вариантов. Все названия, которые надо заменить на туре,
# собраны рядом: путь, цель, ID и список категориальных признаков.
from pathlib import Path
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

SEED = 42  # Один и тот же seed фиксирует разбиения и случайный поиск.
TARGET = "price_thousand_rub"  # Что предсказываем.
ID_COL = "car_id"  # Что сохраняем для отправки, но не даём модели как признак.
CAT_COLS = ["brand", "body_type", "fuel_type", "transmission",
            "service_history", "dealer_code"]

# В этом репозитории пример лежит в kaggles/002. Поиск от текущей папки вверх
# позволяет открыть ноутбук и из корня проекта, и из programming/Конспекты.
# На Kaggle замените DATA_DIR на Path("/kaggle/input/название-набора").
relative_data_dir = Path("kaggles/002 26-12-04")
DATA_DIR = next(
    (parent / relative_data_dir for parent in [Path.cwd(), *Path.cwd().parents]
     if (parent / relative_data_dir / "train.csv").exists()),
    None,
)
if DATA_DIR is None:
    raise FileNotFoundError("Укажите DATA_DIR с train.csv, test.csv и sample_submission.csv")

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

# Фиксируем состав и порядок признаков по test. Целевая колонка в test отсутствует.
# ID намеренно не входит в FEATURES; при другой задаче удалите и признаки из будущего.
FEATURES = [column for column in test_raw.columns if column != ID_COL]
assert TARGET in train_raw.columns and TARGET not in FEATURES
assert set(FEATURES).issubset(train_raw.columns)
assert all(column in FEATURES for column in CAT_COLS)
assert train_raw[TARGET].notna().all(), "В размеченном train не должно быть пустых целей"

print("train/test:", train_raw.shape, test_raw.shape)
print("Цель:", TARGET, "| категорий:", len(CAT_COLS), "| признаков:", len(FEATURES))
""")

md("""
### Подготовка признаков без статистик по всему набору

Здесь каждая операция действует **на одну строку**: строковый пробег переводится в число, пропущенная категория получает постоянную метку. Поэтому эту функцию можно применить до CV без знания validation. Если добавите медиану, OneHotEncoder, TF-IDF или кодирование категории по цели, их `fit` должен выполняться **внутри** каждого обучающего фолда.
""")

code("""
def prepare_features(frame):
    # Берём копию, чтобы не менять исходные train_raw и test_raw на месте.
    # Одинаковый FEATURES гарантирует одинаковый порядок колонок при fit и predict.
    X_ready = frame.loc[:, FEATURES].copy()

    # В учебном наборе пробег хранится как строка, иногда там "unknown" или NaN.
    # errors="coerce" переводит такие значения в числовой NaN; CatBoost его обработает.
    X_ready["mileage_km_text"] = pd.to_numeric(
        X_ready["mileage_km_text"], errors="coerce"
    )

    # Категориальные NaN лучше явно обозначить строкой: CatBoost ожидает
    # строковые/целочисленные значения категорий и не принимает float NaN здесь.
    for column in CAT_COLS:
        X_ready[column] = X_ready[column].fillna("__MISSING__").astype(str)
    return X_ready


X = prepare_features(train_raw)
X_test = prepare_features(test_raw)
y = train_raw[TARGET].to_numpy(dtype=float)

assert X.columns.tolist() == X_test.columns.tolist()
assert len(X) == len(y) and len(X_test) == len(test_raw)
print("Признаки готовы:", X.shape, X_test.shape)
""")

md("""
## 2. Внешняя проверка и стратификация регрессии

`StratifiedKFold` принимает дискретные метки. `price_thousand_rub` непрерывен, поэтому для **разбиения** создаём пять примерно равных групп цен через ранги и `qcut`. Эти группы не передаются модели как признаки и не заменяют настоящую цель.

Внешний фолд мы откладываем **до поиска параметров**. Ни подбор, ни подготовка, обучаемая на данных, не должны смотреть на него. Одна внешняя оценка удобна как экзамен; для более устойчивой оценки можно повторить внешний цикл по нескольким фолдам, если хватает времени.
""")

code("""
def price_bins(values, n_bins=5):
    # Ранги распределяют даже одинаковые цены по почти равным группам.
    # Это только метки для StratifiedKFold, а не новый target для модели.
    ranks = pd.Series(np.asarray(values)).rank(method="first")
    return pd.qcut(ranks, q=n_bins, labels=False).to_numpy()


# Сначала один внешний фолд: по нему оценим уже выбранную конфигурацию.
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
dev_idx, valid_idx = next(outer_cv.split(X, price_bins(y)))
X_dev, X_valid = X.iloc[dev_idx], X.iloc[valid_idx]
y_dev, y_valid = y[dev_idx], y[valid_idx]

# Простой ориентир: всем предсказываем медиану ТОЛЬКО обучающей части.
# MAE этого ориентира нужен, чтобы понять, даёт ли модель реальную пользу.
baseline_pred = np.full(len(y_valid), np.median(y_dev))
print("Размеры dev/valid:", len(dev_idx), len(valid_idx))
print("MAE медианного ориентира:", round(mean_absolute_error(y_valid, baseline_pred), 2))
""")

md("""
## 3. Полное решение без Pipeline: RandomizedSearchCV → оценка → отправка

`RandomizedSearchCV` случайно берёт `n_iter` сочетаний из пространства параметров. Для каждого сочетания он обучает модель на трёх **внутренних** фолдах `dev`, сравнивает средний MAE и затем при `refit=True` обучает победителя на всём `dev`. В sklearn метрика `neg_mean_absolute_error` отрицательна, потому что поиск **максимизирует** score; для обычного MAE меняем знак.

В поиске **нет `eval_set`**: передавать одну и ту же внешнюю проверку каждому внутреннему фолду означало бы использовать её при выборе модели. Число деревьев `iterations` здесь тоже ищется по CV.
""")

code("""
# Сначала умеренный поиск: 8 сочетаний × 3 фолда = 24 обучения.
# Если времени много, увеличьте N_TRIALS и расширьте пространство осмысленно.
N_TRIALS = 8
PARAM_SPACE = {
    "iterations": [400, 700],      # Сколько деревьев разрешаем построить.
    "learning_rate": [0.03, 0.07],  # Размер вклада каждого дерева.
    "depth": [4, 6, 8],             # Сложность отдельного дерева.
    "l2_leaf_reg": [3, 10],         # Сглаживание значений листьев.
    "random_strength": [0.5, 1.5], # Случайность при выборе разбиений на CPU.
}

# Эти настройки одинаковы у всех кандидатов. Категории CatBoost обрабатывает
# сам, поэтому кодирование one-hot для этого варианта не требуется.
BASE_PARAMS = {
    "loss_function": "RMSE",        # Функция, которую CatBoost оптимизирует.
    "eval_metric": "MAE",          # Дополнительная метрика CatBoost; конкурс оценивает MAE.
    "random_seed": SEED,           # Повторяемость обучения.
    "verbose": False,             # Не печатать каждую итерацию во время поиска.
    "allow_writing_files": False, # Не создавать catboost_info в рабочей папке.
    "thread_count": 2,            # Не перегружать процессор множеством одновременных моделей.
}

# Внутренние метки интервалов вычисляем только на dev. Внешний valid не участвует.
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
inner_splits = list(inner_cv.split(X_dev, price_bins(y_dev)))

search_plain = RandomizedSearchCV(
    estimator=CatBoostRegressor(**BASE_PARAMS),
    param_distributions=PARAM_SPACE,
    n_iter=N_TRIALS,
    scoring="neg_mean_absolute_error",  # Чем ближе к нулю, тем меньше MAE.
    cv=inner_splits,
    random_state=SEED,
    n_jobs=1,                   # Один поиск; CatBoost использует thread_count=2.
    refit=True,                # Победитель автоматически переобучится на всём dev.
    error_score="raise",      # Ошибку в параметрах показываем сразу.
)
# cat_features передаём в fit, а не в конструктор: так sklearn может
# корректно клонировать CatBoostRegressor для каждого фолда поиска.
search_plain.fit(X_dev, y_dev, cat_features=CAT_COLS)

# Победителя оцениваем на внешнем valid ровно после завершения поиска.
valid_pred_plain = np.maximum(search_plain.best_estimator_.predict(X_valid), 0)
valid_mae_plain = mean_absolute_error(y_valid, valid_pred_plain)
print("Лучшие параметры:", search_plain.best_params_)
print("Внутренний CV MAE:", round(-search_plain.best_score_, 2))
print("Внешний validation MAE:", round(valid_mae_plain, 2))
""")

code("""
# Смотрим не только на одну цифру: близкие результаты не стоит трактовать
# как доказательство, что один конкретный набор параметров всегда лучше.
search_table = pd.DataFrame(search_plain.cv_results_)
display(search_table[[
    "rank_test_score", "mean_test_score", "std_test_score", "params"
]].sort_values("rank_test_score").head(8))
""")

md("""
### Финальная модель и файл отправки

После выбора настроек обучаем **новый** CatBoost на всём размеченном `train`. Не добавляем в обучение test и не используем скрытые ответы. Для цены допустимо ограничить прогноз снизу нулём; ту же обработку мы применили при оценке validation.
""")

code("""
# Лучшие параметры поиска относятся только к CatBoost, без префиксов.
final_plain = CatBoostRegressor(**BASE_PARAMS, **search_plain.best_params_)
final_plain.fit(X, y, cat_features=CAT_COLS)

# predict получает test с тем же составом и порядком колонок, что при fit.
test_pred_plain = np.maximum(final_plain.predict(X_test), 0)
assert len(test_pred_plain) == len(test_raw)
assert np.isfinite(test_pred_plain).all()

# Образец отправки задаёт нужные колонки и порядок ID. Проверяем совпадение
# до записи: иначе хороший прогноз может оказаться привязан не к той строке.
assert sample_submission[ID_COL].equals(test_raw[ID_COL])
submission_plain = sample_submission.copy()
submission_plain[TARGET] = test_pred_plain
assert submission_plain.columns.tolist() == sample_submission.columns.tolist()
assert len(submission_plain) == len(test_raw)
assert submission_plain[ID_COL].is_unique

plain_path = Path("submission_catboost.csv")
submission_plain.to_csv(plain_path, index=False)
print("Сохранено:", plain_path.resolve(), "| строк:", len(submission_plain))
display(submission_plain.head(3))
""")

md("""
## 4. То же решение с Pipeline

`Pipeline` хранит два шага: нашу подготовку таблицы и CatBoost. На каждом фолде `RandomizedSearchCV` вызывает `fit` **всей цепочки**; на validation применяется тот же порядок действий. Вложенный параметр модели пишется как `model__depth`, `model__iterations` и т. п.

Здесь `prepare_features` не учит статистики, поэтому оба варианта должны давать близкие результаты при одинаковых разбиениях и параметрах. Если добавите обучаемый преобразователь, Pipeline станет особенно важен: он переобучит его отдельно на train каждого фолда.
""")

code("""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Вариант с Pipeline начинает с ИСХОДНЫХ таблиц без ручной подготовки.
# FunctionTransformer вызывает ту же prepare_features внутри каждого fit/predict.
X_raw = train_raw.loc[:, FEATURES].copy()
X_test_raw = test_raw.loc[:, FEATURES].copy()
X_dev_raw, X_valid_raw = X_raw.iloc[dev_idx], X_raw.iloc[valid_idx]

pipe = Pipeline([
    ("prepare", FunctionTransformer(prepare_features, validate=False)),
    ("model", CatBoostRegressor(**BASE_PARAMS)),
])

# Параметры относятся к шагу "model", поэтому перед именем нужен model__.
PIPE_PARAM_SPACE = {f"model__{name}": values
                    for name, values in PARAM_SPACE.items()}
search_pipe = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=PIPE_PARAM_SPACE,
    n_iter=N_TRIALS,
    scoring="neg_mean_absolute_error",
    cv=inner_splits,           # Ровно те же фолды, что в варианте без Pipeline.
    random_state=SEED,         # Ровно те же случайно выбранные сочетания.
    n_jobs=1,
    refit=True,
    error_score="raise",
)
# В Pipeline параметр fit финального шага записывается как model__cat_features.
search_pipe.fit(X_dev_raw, y_dev, model__cat_features=CAT_COLS)

# Pipeline.predict сам вызывает prepare.transform, потом model.predict.
valid_pred_pipe = np.maximum(search_pipe.best_estimator_.predict(X_valid_raw), 0)
valid_mae_pipe = mean_absolute_error(y_valid, valid_pred_pipe)
print("Лучшие параметры Pipeline:", search_pipe.best_params_)
print("Внутренний CV MAE:", round(-search_pipe.best_score_, 2))
print("Внешний validation MAE:", round(valid_mae_pipe, 2))
""")

code("""
# Финальный Pipeline учим заново на всех размеченных строках.
# get_params/set_params здесь не нужны: best_estimator_ уже содержит победителя,
# но создаём новую цепочку для ясного отделения поиска от финального обучения.
final_pipe = Pipeline([
    ("prepare", FunctionTransformer(prepare_features, validate=False)),
    ("model", CatBoostRegressor(**BASE_PARAMS)),
])
final_pipe.set_params(**search_pipe.best_params_)
final_pipe.fit(X_raw, y, model__cat_features=CAT_COLS)

# В test снова используем исходные строки; подготовка живёт внутри Pipeline.
test_pred_pipe = np.maximum(final_pipe.predict(X_test_raw), 0)
assert np.isfinite(test_pred_pipe).all() and len(test_pred_pipe) == len(test_raw)
assert sample_submission[ID_COL].equals(test_raw[ID_COL])
submission_pipe = sample_submission.copy()
submission_pipe[TARGET] = test_pred_pipe
assert submission_pipe.columns.tolist() == sample_submission.columns.tolist()
assert submission_pipe[ID_COL].is_unique

pipe_path = Path("submission_catboost_pipeline.csv")
submission_pipe.to_csv(pipe_path, index=False)
print("Сохранено:", pipe_path.resolve(), "| строк:", len(submission_pipe))
display(submission_pipe.head(3))
""")

md("""
### Где место `eval_set` и ранней остановки?

`eval_set` — аргумент **`fit`**, а не обычный параметр модели. Например, `model.fit(X_train, y_train, eval_set=(X_stop, y_stop), early_stopping_rounds=80, use_best_model=True)`. Он нужен, чтобы наблюдать метрику на отложенных строках и остановить обучение. **Не используйте внешний контрольный valid или test как `eval_set` при поиске параметров**, если потом хотите считать оценку на них независимой. Для ранней остановки выделите отдельный stop-набор внутри обучающей части и оставьте внешний valid для финальной проверки.

Обычный sklearn `Pipeline` не преобразует автоматически данные внутри `model__eval_set` через предыдущие шаги. Если передать туда сырую таблицу при обучаемой подготовке, модель увидит данные в другом виде. Поэтому в двух основных шаблонах `iterations` выбирается через CV без `eval_set`. Когда нужен ранний стоп с Pipeline, готовьте `eval_set` тем же уже обученным преобразователем или пишите специальную обёртку; простое `model__eval_set=(X_stop, y_stop)` не решает задачу.
""")

md("""
## 5. Параметры CatBoost в порядке принятия решений

### 5.1. Сначала задача и метрики

| Параметр | За что отвечает | Что передавать на старте |
| --- | --- | --- |
| `loss_function` | Функция, которую CatBoost **оптимизирует**. Определяет тип задачи. | Регрессия `"RMSE"`; если важна стойкость к выбросам, проверьте `"MAE"`. Бинарная классификация `"Logloss"`; многоклассовая `"MultiClass"`. |
| `eval_metric` | Метрика для наблюдения, выбора лучшей итерации и ранней остановки при наличии validation. **Не меняет** оптимизируемую функцию. | Метрика тура, если CatBoost её поддерживает: например `"MAE"` для регрессии или `"AUC"` для бинарной классификации. |
| `custom_metric` | Дополнительные метрики **только для отчёта**. Не выбирают лучшую итерацию. | Обычно пропустите. Для анализа: `custom_metric=["RMSE", "MAE"]` в регрессии. |

Пример: `loss_function="RMSE", eval_metric="MAE"` означает обучение по RMSE и наблюдение MAE. `scoring="neg_mean_absolute_error"` у `RandomizedSearchCV` задаётся отдельно и именно по нему выбираются параметры поиска.
""")

md("""
### 5.2. Затем размер и регуляризация модели

| Параметр | За что отвечает | Что передавать на старте |
| --- | --- | --- |
| `iterations` | Верхняя граница числа деревьев. | `500–1000` как рабочий диапазон; при маленьком `learning_rate` часто нужно больше. В нашем поиске `400` или `700`. |
| `learning_rate` | Насколько сильно каждое дерево меняет общий прогноз. | Начните с `0.03–0.1`; меньший шаг обычно требует больше `iterations`. |
| `depth` | Глубина дерева, способность ловить сложные взаимодействия. | Начните с `4`, `6`, `8`; глубже — больше риск переобучения и время. |
| `l2_leaf_reg` | L2-регуляризация значений листьев. | `3` как опорное значение; при переобучении проверьте `10` и сравните по CV. |
| `random_strength` | Добавляет случайность к оценкам разбиений, влияет на выбор структуры дерева. | `1` как опора; на CPU можно проверить `0.5`, `1.5` или `2`. **Пишется `random_strength`, не `random_strenght`.** |
| `random_seed` | Фиксирует случайность обучения. | Любое постоянное целое, например `42`; держите одинаковым при сравнении. |

Это **точки старта для поиска**, а не универсально лучшие значения. Сравнивайте средний результат и разброс по корректным фолдам. `random_strength` из этой таблицы поддерживается на CPU; наборы параметров для GPU проверяйте отдельно.
""")

md("""
### 5.3. Форма дерева и данные: меняйте только при понятной причине

| Параметр | За что отвечает | Что передавать на старте |
| --- | --- | --- |
| `grow_policy` | Как растёт дерево: симметрично, по уровням или по листьям. | `"SymmetricTree"` или просто оставьте значение по умолчанию. `"Depthwise"`/`"Lossguide"` исследуйте отдельным экспериментом; у них иные ограничения. |
| `score_function` | Как оцениваются кандидаты на очередное разбиение дерева. Это **не метрика соревнования**. | Оставьте `"Cosine"` по умолчанию. На CPU доступен также `"L2"`; `NewtonCosine`/`NewtonL2` относятся к GPU. |
| `ignored_features` | Колонки, которые CatBoost не использует при обучении. | Обычно `None`. Надёжнее вообще убрать ID и признаки из будущего из `X`; если надо исключить внутри модели — список имён, например `["dealer_code"]`. |
| `has_time` | Использует порядок строк при внутренних перестановках CatBoost. | Обычно `False`. `True` только при осмысленном порядке строк и предварительной сортировке; **не заменяет** временную валидацию. |

Для `grow_policy="Lossguide"` нельзя использовать `score_function="Cosine"`; на CPU доступные варианты ещё уже. Не смешивайте сразу несколько редких настроек: сначала сильный базовый шаблон.
""")

md("""
### 5.4. Только для классификации

| Параметр | За что отвечает | Что передавать на старте |
| --- | --- | --- |
| `class_weights` | Явно умножает вес объектов разных классов. | При обоснованном дисбалансе: например `{0: 1, 1: 3}`. Подбирайте по правильной метрике; в регрессии не применяйте. |
| `auto_class_weights` | Автоматически считает веса классов. | `"Balanced"` или более мягкое `"SqrtBalanced"` как отдельный опыт; обычно оставьте `None`. |

`class_weights`, `auto_class_weights` и `scale_pos_weight` **не задают вместе**. Веса меняют обучение, но не исправляют неправильный split или утечку.
""")

md("""
### 5.5. Аргумент `fit`, а не параметр конструктора

| Аргумент | За что отвечает | Что передавать |
| --- | --- | --- |
| `eval_set` | Отдельный набор для наблюдения `eval_metric`, выбора лучшей итерации и ранней остановки. | `eval_set=(X_stop, y_stop)` или `Pool` со stop-данными. Только строки, не участвовавшие в данном `fit`; **никогда не test соревнования**. |

```python
# Пример одного обучения, когда stop-набор выделен заранее внутри train.
model = CatBoostRegressor(
    loss_function="RMSE", eval_metric="MAE",
    iterations=1500, learning_rate=0.05, depth=6, random_seed=42,
)
model.fit(
    X_train, y_train, cat_features=cat_cols,
    eval_set=(X_stop, y_stop), early_stopping_rounds=80,
    use_best_model=True, verbose=False,
)
print(model.best_iteration_)  # Индекс с нуля; число сохранённых деревьев смотрите через tree_count_.
```
""")

md("""
## 6. Что делать и чего избегать на туре

| Делайте | Избегайте |
| --- | --- |
| Сначала прочитайте метрику и `sample_submission` | Не угадывайте, нужны `predict` или `predict_proba` |
| Оставьте независимую проверку до поиска параметров | Не выбирайте параметры по внешнему valid или public leaderboard |
| Выберите фолды по природе данных: IID, группы, время | Не применяйте случайный StratifiedKFold к будущим датам и повторным объектам |
| Убирайте ID, цель и признаки из будущего до обучения | Не передавайте test или скрытые ответы в `fit`/`eval_set` |
| На каждом фолде обучайте статистические преобразования только на train | Не учите медиану, OneHot, TF-IDF и target encoding на всём датасете до CV |
| Сверяйте порядок и размер отправки с образцом | Не сортируйте ID отдельно от прогнозов |
| Сохраните seed, лучшие параметры, CV и validation MAE | Не меняйте много вещей сразу без записи результата |

**Маршрут для запоминания:** `read → features → honest split → baseline → RandomizedSearchCV → outer validation → final fit → predict test → submission checks`.

Источники по API: [параметры CatBoost](https://catboost.ai/docs/en/references/training-parameters/common), [`fit` и `eval_set`](https://catboost.ai/docs/en/concepts/python-reference_catboost_fit), [`RandomizedSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html), [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html). Подробное объяснение Pipeline — [отдельный урок](../class13:%20gradient%20boosting/pipelines.ipynb).
""")


def build():
    """Validate and write the standalone notebook."""
    notebook = nbf.v4.new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbf.validate(notebook)
    output = HERE.parent / "Конспекты" / "Конспект CatBoost.ipynb"
    nbf.write(notebook, output)
    print("Wrote", output, "with", len(CELLS), "cells")


if __name__ == "__main__":
    build()
