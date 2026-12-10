"""Build the separate Pipeline lesson with ten checked exercises."""

from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
cells = []


def M(source):
    cells.append(nbf.v4.new_markdown_cell(source.strip()))


def C(source):
    cells.append(nbf.v4.new_code_cell(source.strip()))


M("""
# Отдельный урок: Pipeline и подготовка признаков

Этот ноутбук дополняет урок по CatBoost. Здесь подробно разбираем, как связать обработку данных и модель в scikit-learn. Основной урок по бустингу можно проходить без этого материала.

**Маршрут:** отдельный преобразователь → последовательный Pipeline → несколько типов колонок в ColumnTransformer → защита от утечки → подбор параметров и CV → 10 практических задач.

После урока вы сможете объяснить, что именно происходит при fit, transform и predict, безопасно обработать пропуски, категории и текст, а затем проверить собственные решения тестами.
""")

M("""
## 1. Зачем объединять шаги

Обычная табличная задача часто требует нескольких операций: заполнить пропуски, превратить категории и текст в числа, масштабировать значения, обучить модель. Если делать это вручную для train, validation и test, легко случайно применить разные правила или вычислить статистики по validation заранее.

**Pipeline** хранит шаги в нужном порядке. Один вызов fit обучает и преобразователи, и финальную модель. Затем predict применяет **уже обученные** преобразователи к новым строкам и передаёт результат модели.

Это не особая модель и не способ автоматически улучшить метрику. Pipeline делает процесс повторяемым и помогает держать границу между обучением и проверкой. [Руководство scikit-learn](https://scikit-learn.org/stable/modules/compose) отдельно подчёркивает риск утечки, если обучать масштабирование или заполнение пропусков до CV.
""")

M("""
![Путь подготовки признаков](assets/10_feature_paths.png)

*Для леса разные типы колонок сначала превращаются в числовую матрицу; Pipeline связывает эту подготовку с моделью.*
""")

M("""
### Три главных метода

| Метод | Что делает | Когда применяется |
| --- | --- | --- |
| fit(X, y) | Запоминает правила из train; у финальной модели обучает параметры | Только на обучающих строках |
| transform(X) | Применяет ранее выученные правила, не переобучая их | К train, validation и test после fit |
| fit_transform(X, y) | Обучает преобразователь и сразу обрабатывает X | Внутри обучения очередного шага |

У SimpleImputer после fit появляется медиана или среднее train. У StandardScaler — среднее и масштаб train. У OneHotEncoder — список категорий train. У TF-IDF — словарь и веса слов train. **Validation не должна участвовать в этих вычислениях.**
""")

C("""
# Импортируем только инструменты отдельной темы.
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, KFold, StratifiedKFold,
    TimeSeriesSplit, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

SEED = 42  # Один seed позволяет сравнить эксперименты на одинаковых разбиениях.
""")

M("""
## 2. Сначала один преобразователь

Пусть в одной числовой колонке есть пропуск. SimpleImputer(strategy="mean") при fit запоминает среднее **только переданных строк**. Метод transform заменяет пропуски этой сохранённой величиной. MinMaxScaler затем запоминает минимум и максимум обработанного train.

В следующей ячейке validation содержит большое значение 100. Оно может оказаться за диапазоном [0, 1] после преобразования — это нормально: scaler не должен заново подгоняться под validation.
""")

C("""
# Маленький train с пропуском и отдельная, очень непохожая проверочная строка.
numeric_train = np.array([[1.0], [3.0], [np.nan]])
numeric_valid = np.array([[100.0], [np.nan]])

# Два преобразователя идут последовательно: сначала заполнение, потом масштаб.
simple_steps = Pipeline([
    ("fill", SimpleImputer(strategy="mean")),
    ("scale", MinMaxScaler()),
])
# fit_transform обучает оба шага на train и сразу преобразует train.
train_ready = simple_steps.fit_transform(numeric_train)
# transform применяет выученные среднее, минимум и максимум к validation.
valid_ready = simple_steps.transform(numeric_valid)
print("Среднее train:", simple_steps.named_steps["fill"].statistics_)
print("Train после подготовки:", train_ready.ravel())
print("Validation после подготовки:", valid_ready.ravel())
""")

M("""
### Что происходит внутри Pipeline.fit

Для цепочки из преобразователей A → B → модели M:

1. A.fit_transform получает исходный train.
2. B.fit_transform получает результат A на том же train.
3. M.fit получает обработанные признаки и y.

При Pipeline.predict новые строки проходят A.transform → B.transform → M.predict. Финальный шаг обычно не имеет transform, потому что он предсказывает ответ. Если последним шагом тоже стоит преобразователь, весь Pipeline можно использовать как преобразователь.

Имена шагов выбираете вы. По ним можно получить обученный шаг через named_steps и изменить параметр вложенной модели через двойное подчёркивание: model__alpha.
""")

M("""
| Этап | Обучение: `fit(X_train, y_train)` | Прогноз: `predict(X_new)` |
| --- | --- | --- |
| Заполнение | Находит медиану в train и заменяет пропуски | Берёт **ту же** медиану для новых строк |
| Масштабирование | Находит среднее и разброс обработанного train | Берёт **те же** числа для новых строк |
| Модель | Подбирает веса по обработанному train и ответам | Получает обработанные новые строки и выдаёт прогноз |

Здесь `fit` у всей цепочки не означает, что каждый шаг просто получает исходную таблицу. Выход предыдущего шага становится входом следующего. Поэтому порядок шагов влияет на результат.
""")

M("""
## 3. Добавляем модель

На числовой регрессии Pipeline хранит и подготовку, и Ridge. После fit у заполнителя есть выученная статистика, у Ridge — веса. При predict порядок обработки тот же, что при обучении.
""")

C("""
# Числовые признаки и ответ для маленького примера.
X_demo = pd.DataFrame({"distance": [1.0, 2.0, np.nan, 4.0, 5.0]})
y_demo = np.array([3.0, 5.0, 6.0, 9.0, 11.0])

# Имена "prep" и "model" пригодятся для доступа к вложенным шагам.
reg_demo = Pipeline([
    ("prep", Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])),
    ("model", Ridge(alpha=1.0)),
])
reg_demo.fit(X_demo, y_demo)
print("Медиана обучения:", reg_demo.named_steps["prep"].named_steps["fill"].statistics_)
print("Прогноз для нового расстояния:", reg_demo.predict(pd.DataFrame({"distance": [3.0]})))
""")

M("""
## 4. Где возникает утечка

Представьте train со значениями 1, 3 и пропуском, а validation со значением 1000. Правильная медиана train равна 2. Если сначала объединить train и validation, а потом обучить заполнение и масштабирование, validation повлияет на правила подготовки.

На одном split это иногда меняет результат немного, но при CV ошибка повторяется много раз. **Подготовка должна быть внутри Pipeline, который fit вызывается отдельно на train каждого фолда.** Попасть в сам вызов fit может только обучающая часть фолда.
""")

C("""
X_fit = pd.DataFrame({"x": [1.0, 3.0, np.nan]})
X_check = pd.DataFrame({"x": [1000.0, np.nan]})
leakage_safe = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
# Обучаем статистики только на X_fit.
leakage_safe.fit(X_fit)
print("Медиана train:", leakage_safe.named_steps["fill"].statistics_[0])
# Большое validation-значение остаётся большим: масштаб не подгонялся под него.
print("Validation:", leakage_safe.transform(X_check).ravel())
""")

M("""
<details><summary>Проверьте себя: почему нельзя вызвать fit_transform отдельно для validation?</summary>

Потому что он заново обучит медиану, масштаб или словарь на проверочных строках. После fit(train) для validation нужен только transform(validation).

</details>
""")

M("""
## 5. Разные колонки требуют разных правил

ColumnTransformer применяет преобразования **параллельно** к выбранным колонкам, а затем соединяет результаты в одну матрицу.

| Ветка | Пример | Возможная подготовка |
| --- | --- | --- |
| Числовая | возраст, температура | медиана → StandardScaler |
| Категориальная | район, тип устройства | частая категория → OneHotEncoder |
| Текстовая | заметка инженера | TF-IDF |

Параметр remainder="drop" удаляет колонки, не указанные ни в одной ветке. Это удобно для ID, но каждый важный признак нужно включить явно. OneHotEncoder(handle_unknown="ignore") не падает при категории, которой не было в train; её индикаторы будут нулевыми.
""")

C("""
# В таблице два типа признаков и служебный ID.
mixed = pd.DataFrame({
    "temperature": [40.0, np.nan, 55.0, 60.0],
    "site": ["цех", "склад", "цех", "склад"],
    "record_id": [101, 102, 103, 104],
})
# Ветка num видит только temperature, ветка cat — только site.
mixed_prep = ColumnTransformer([
    ("num", Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), ["temperature"]),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["site"]),
], remainder="drop")
# fit_transform обучает обе ветки на одних train-строках и соединяет выходы.
mixed_matrix = mixed_prep.fit_transform(mixed)
print("Форма: 4 строки × 3 числовые колонки:", mixed_matrix.shape)
print("Имена колонок:", mixed_prep.get_feature_names_out())
print("ID отсутствует в результате:", "record_id" not in " ".join(mixed_prep.get_feature_names_out()))
# Покажем готовую матрицу: каждое исходное site стало индикатором своей категории.
display(pd.DataFrame(mixed_matrix, columns=mixed_prep.get_feature_names_out()))
""")

M("""
### Как добавляется текст

TfidfVectorizer получает одномерный список строк и возвращает разреженную матрицу «строка × слово». Поэтому в ColumnTransformer текстовую колонку выбирают **строкой** (например, "note"), а числовые и категориальные — списками имён. Если выбрать текст как ["note"], векторизатор получит двумерную таблицу и может выдать ошибку.

Словарь TF-IDF обучается на train при fit. Для новых текстов transform использует тот же словарь; незнакомые слова просто не добавляют новые колонки. Пропущенные текстовые значения заранее замените пустыми строками. Разреженную матрицу обычно не переводят в плотную на больших данных из-за памяти.
""")

C("""
# Текст содержит сигнал, а числовая и категориальная колонки здесь вспомогательные.
text_frame = pd.DataFrame({
    "temperature": [50., 52., 49., 51., 50., 48.],
    "site": ["A", "A", "B", "B", "A", "B"],
    "note": ["сильный шум", "обычный осмотр", "сильная вибрация",
             "плановая проверка", "авария насос", "норма"],
})
text_target = np.array([1, 0, 1, 0, 1, 0])
text_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), ["temperature"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["site"]),
    # Одинарное имя "note" передаёт векторизатору Series, а не DataFrame.
    ("text", TfidfVectorizer(), "note"),
])
text_pipe = Pipeline([
    ("prep", text_prep),
    ("model", LogisticRegression(max_iter=1000)),
])
text_pipe.fit(text_frame, text_target)
print("Вероятность класса 1:", np.round(text_pipe.predict_proba(text_frame)[:, 1], 3))
# Словарь учится только во время fit; при predict его размер уже не меняется.
print("Слова из train:", text_pipe.named_steps["prep"].named_transformers_["text"].get_feature_names_out())
""")

M("""
## 6. Параметры вложенных шагов и CV

У Pipeline есть get_params: он показывает параметры всей цепочки. Вложенное имя записывается как **имя шага + два подчёркивания + имя параметра**. Например, model__alpha меняет alpha у Ridge, а prep__num__fill__strategy может менять стратегию заполнения в ветке num, если имена шагов заданы именно так.

GridSearchCV получает **весь Pipeline**. На каждом фолде он создаёт свежую копию цепочки, обучает преобразования только на train этого фолда, проверяет на validation, выбирает лучшие параметры и при refit=True обучает выбранную цепочку на всём переданном наборе. Если передать ему уже преобразованную по всем строкам матрицу, защита от утечки потеряется.
""")

C("""
# По двойному подчёркиванию находим параметр финальной модели.
print("Текущая регуляризация:", reg_demo.get_params()["model__alpha"])
# set_params изменяет конфигурацию; после этого модель нужно снова обучить.
reg_demo.set_params(model__alpha=10.0)
reg_demo.fit(X_demo, y_demo)
print("Новая регуляризация:", reg_demo.named_steps["model"].alpha)

# В поиске перебираются только 3 варианта; так учебный пример выполняется быстро.
search = GridSearchCV(
    estimator=reg_demo,
    param_grid={"model__alpha": [0.01, 1.0, 10.0]},
    scoring="neg_mean_absolute_error",  # sklearn максимизирует score: меньше MAE -> больше -MAE.
    cv=3,
)
search.fit(X_demo, y_demo)
print("Выбранные параметры:", search.best_params_)
# cv_results_ показывает все проверенные варианты, а не только победителя.
display(pd.DataFrame(search.cv_results_)[["param_model__alpha", "mean_test_score", "rank_test_score"]])
""")

M("""
### CV с группами и временем

Pipeline защищает подготовку от утечки **внутри** фолда, но не выбирает за вас правильные фолды. Повторные записи устройства требуют GroupKFold: один device_id не должен быть в train и validation одновременно. Для прогноза будущего нужен TimeSeriesSplit или последние даты: fit не должен видеть более поздние строки.

Проверяйте схему разбиения до подбора параметров. Даже безупречный Pipeline на неверных фолдах даст слишком оптимистичную оценку.
""")

M("""
![Обычная, групповая и временная проверка](assets/05_validation_schemes.png)

*На каждом фолде Pipeline обучается только на синих строках. Оранжевые строки служат проверкой; правила подготовки для них берутся из train.*
""")

C("""
# Временной пример: индексы заранее упорядочены от прошлого к будущему.
time_cv = TimeSeriesSplit(n_splits=3)
for train_idx, valid_idx in time_cv.split(np.arange(20)):
    print(f"train до {train_idx.max()}, validation с {valid_idx.min()}")
    assert train_idx.max() < valid_idx.min()

# Групповой пример: три записи каждой сущности не разделяются между частями.
groups_demo = np.repeat(np.arange(8), 3)
group_cv = GroupKFold(n_splits=4)
for train_idx, valid_idx in group_cv.split(np.zeros((24, 1)), groups=groups_demo):
    assert set(groups_demo[train_idx]).isdisjoint(groups_demo[valid_idx])
print("Групповые фолды без пересечений")
""")

M("""
## 7. Частые ошибки

- Подготовка до train/validation split или до CV.
- fit_transform на validation вместо transform.
- Разные списки колонок и порядок признаков при fit и predict.
- Необработанная новая категория в OneHotEncoder.
- Текстовая колонка передана в TfidfVectorizer как двумерный DataFrame.
- Случайные фолды для повторных устройств или будущих дат.
- Предположение, что Pipeline сам исправит признак из будущего.

Ниже — десять задач. Они идут от двух простых шагов к полноценной обработке таблицы, тексту и нескольким схемам CV. Задания можно решать независимо, но полезно переиспользовать функции из предыдущих задач. В тестах есть новые строки, пропуски и проверки границы train/validation.
""")

C("""
# Если ноутбук открыт из другой папки, найдём tests_pipelines.py рядом с уроком.
import sys
from pathlib import Path
for folder in [Path.cwd(), *Path.cwd().parents,
               Path.cwd() / "programming" / "class13: gradient boosting"]:
    if (folder / "tests_pipelines.py").exists():
        sys.path.insert(0, str(folder))
        break
from tests_pipelines import *
print("Проверки заданий загружены")
""")

M("""
### Задача 1. Числовые шаги

Напишите numeric_steps(): верните Pipeline с шагами **imputer** = SimpleImputer(strategy="median") и **scaler** = StandardScaler в этом порядке. Проверьте его на числах с пропуском. Почему заполнение должно идти до масштабирования?
""")
C("""
def numeric_steps():
    # Создайте и верните Pipeline из двух шагов.
    # Не вызывайте fit здесь: функция только собирает цепочку.
    pass

# test_task1(numeric_steps)
""")

M("""
### Задача 2. Категории

Напишите categorical_steps(): верните Pipeline с **imputer** = SimpleImputer(strategy="most_frequent") и **onehot** = OneHotEncoder(handle_unknown="ignore", sparse_output=False). Проверьте, что пропуск и новая категория не ломают transform.
""")
C("""
def categorical_steps():
    # Сначала заполните пропуск наиболее частой категорией train.
    # Затем создайте отдельные индикаторы категорий.
    pass

# test_task2(categorical_steps)
""")

M("""
### Задача 3. ColumnTransformer

Напишите make_mixed_preprocessor(numeric_cols, categorical_cols). Верните ColumnTransformer с ветками **num** и **cat**, используя решения задач 1–2. Все остальные колонки удалите через remainder="drop". Обратите внимание на служебный ID в тесте.
""")
C("""
def make_mixed_preprocessor(numeric_cols, categorical_cols):
    # Передайте разные списки колонок двум разным веткам.
    # Не обучайте ColumnTransformer внутри этой функции.
    pass

# test_task3(make_mixed_preprocessor)
""")

M("""
### Задача 4. Регрессионная цепочка

Напишите make_regression_pipeline(numeric_cols, categorical_cols, alpha). Верните Pipeline с шагами **prep** = ваш ColumnTransformer и **model** = Ridge(alpha=alpha). Функция собирает цепочку; fit будет вызван позже.
""")
C("""
def make_regression_pipeline(numeric_cols, categorical_cols, alpha):
    # Подготовка должна находиться внутри той же цепочки, что и Ridge.
    pass

# test_task4(make_regression_pipeline)
""")

M("""
### Задача 5. Классификационная цепочка

Напишите make_classification_pipeline(numeric_cols, categorical_cols, C). Последний шаг **model** = LogisticRegression(C=C, max_iter=1000). Верните Pipeline, который после fit поддерживает predict_proba для новых строк.
""")
C("""
def make_classification_pipeline(numeric_cols, categorical_cols, C):
    # Переиспользуйте схему подготовки из задачи 3.
    # Не спутайте регуляризацию C у LogisticRegression с alpha у Ridge.
    pass

# test_task5(make_classification_pipeline)
""")

M("""
### Задача 6. Граница train и validation

Напишите transform_train_valid(train, valid). Создайте числовой Pipeline из задачи 1, обучите его **только на train** и верните (fitted_pipeline, train_matrix, valid_matrix). Проверочная таблица содержит значение 1000; оно не должно изменить медиану и масштаб train.
""")
C("""
def transform_train_valid(train, valid):
    # На train используйте fit_transform; на valid — только transform.
    # Не меняйте исходные DataFrame на месте.
    pass

# test_task6(transform_train_valid)
""")

M("""
### Задача 7. Поиск alpha без утечки

Напишите search_alpha(X, y, alpha_values). Внутри GridSearchCV должен находиться **весь регрессионный Pipeline** для числовой колонки x и категории zone. Переберите model__alpha по alpha_values, используйте трёхкратный KFold с shuffle=True, random_state=42, scoring="neg_mean_absolute_error" и refit=True. Верните обученный объект GridSearchCV.
""")
C("""
def search_alpha(X, y, alpha_values):
    # Сначала соберите Pipeline, затем передайте ЕГО в GridSearchCV.
    # GridSearchCV.fit должен получить исходный DataFrame, не готовую матрицу.
    pass

# test_task7(search_alpha)
""")

M("""
### Задача 8. Временная проверка

Напишите time_cv_mae(X, y). Строки уже отсортированы от прошлого к будущему. Используйте TimeSeriesSplit(n_splits=3), регрессионный Pipeline для x и zone с alpha=1, обучайте новую цепочку на каждом фолде. Верните (scores, splits): три **положительных MAE** и список трёх пар индексов (train_idx, valid_idx).
""")
C("""
def time_cv_mae(X, y):
    # Сначала получите фолды TimeSeriesSplit.
    # В каждом фолде fit видит только ранние строки, predict — поздние.
    pass

# test_task8(time_cv_mae)
""")

M("""
### Задача 9. Проверка по устройствам

Напишите group_cv_auc(X, y, groups). Используйте GroupKFold(n_splits=4) и классификационный Pipeline для signal и site с C=1. Создавайте новую модель на каждом фолде, считайте ROC AUC по вероятностям класса 1. Верните (scores, splits), где splits — список пар индексов; ни одна группа не должна пересекать две стороны.
""")
C("""
def group_cv_auc(X, y, groups):
    # groups определяет разбиение, но не обязан быть входным признаком модели.
    # Для AUC используйте predict_proba(... )[:, 1], не predict.
    pass

# test_task9(group_cv_auc)
""")

M("""
### Задача 10. Таблица и свободный текст

Напишите make_text_pipeline(). ColumnTransformer должен обрабатывать temperature как число, site как категорию, note через TfidfVectorizer. Затем обучается LogisticRegression(max_iter=1000). Текстовую колонку в ColumnTransformer передайте строкой "note", а не списком ["note"]. Назовите общие шаги **prep** и **model**. Функция возвращает необученный Pipeline.
""")
C("""
def make_text_pipeline():
    # Ветка текста должна действительно попадать в общую матрицу признаков.
    # Для site предусмотрите новую категорию при predict.
    pass

# test_task10(make_text_pipeline)
""")

M("""
## После решения

Раскомментируйте вызов test_taskN под каждой задачей. Проверки сообщат, какая функция ещё требует исправления. Затем объясните своими словами:

1. Какие методы вызываются при Pipeline.fit и Pipeline.predict?
2. Почему Pipeline должен лежать **внутри** GridSearchCV, а не только перед ним?
3. Что Pipeline решает автоматически, а что остаётся вашей ответственностью при выборе групп, времени и признаков?

Документация: [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [составные преобразования](https://scikit-learn.org/stable/modules/compose), [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbf.validate(notebook)
nbf.write(notebook, HERE / "pipelines.ipynb")
print("Wrote", len(cells), "cells")
