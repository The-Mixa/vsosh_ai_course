"""Проверки десяти заданий из pipelines.ipynb.

В ноутбуке вызовите test_task1(numeric_steps), затем аналогично для
остальных функций. Каждая проверка сообщает результат и возвращает bool.
"""

import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


__all__ = [f"test_task{i}" for i in range(1, 11)]


def _check(number, name, candidate, checks):
    """Run several cases but print one short result for the student."""
    if not callable(candidate):
        print(f"Задача {number}. {name}: ❌ передайте функцию без скобок")
        return False
    try:
        # Student functions may print intermediate values; the test message
        # should stay readable even when they do.
        with contextlib.redirect_stdout(io.StringIO()):
            checks(candidate)
    except Exception as exc:
        print(f"Задача {number}. {name}: ❌ {type(exc).__name__}: {exc}")
        return False
    print(f"Задача {number}. {name}: все проверки пройдены ✅")
    return True


def _dense(values):
    """Convert the tiny matrices in tests to ndarray, including sparse output."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values)


def test_task1(candidate):
    def checks(fn):
        pipe = fn()
        assert isinstance(pipe, Pipeline), "верните sklearn.pipeline.Pipeline"
        assert isinstance(pipe.named_steps.get("imputer"), SimpleImputer), "назовите шаг заполнения imputer"
        assert isinstance(pipe.named_steps.get("scaler"), StandardScaler), "назовите шаг масштаба scaler"
        assert pipe.named_steps["imputer"].strategy == "median", "нужна медиана, а не среднее"
        X = np.array([[1.0], [3.0], [np.nan]])
        transformed = _dense(pipe.fit_transform(X))
        assert transformed.shape == (3, 1)
        assert np.isfinite(transformed).all(), "после обработки не должно остаться NaN"
        assert np.isclose(pipe.named_steps["imputer"].statistics_[0], 2.0), "медиана train должна быть 2"
        assert np.isclose(transformed.mean(), 0.0, atol=1e-8), "StandardScaler должен центрировать train"
        assert np.isclose(transformed.std(), 1.0, atol=1e-8), "StandardScaler должен масштабировать train"
    return _check(1, "числовой Pipeline", candidate, checks)


def test_task2(candidate):
    def checks(fn):
        pipe = fn()
        assert isinstance(pipe, Pipeline), "верните Pipeline"
        assert isinstance(pipe.named_steps.get("imputer"), SimpleImputer)
        encoder = pipe.named_steps.get("onehot")
        assert isinstance(encoder, OneHotEncoder), "назовите кодировщик onehot"
        assert pipe.named_steps["imputer"].strategy == "most_frequent"
        assert encoder.handle_unknown == "ignore", "новую категорию нужно игнорировать"
        train = pd.DataFrame({"zone": ["центр", "юг", np.nan, "центр"]})
        train_matrix = _dense(pipe.fit_transform(train))
        assert train_matrix.shape == (4, 2), "ожидаются два индикатора категорий"
        assert np.array_equal(train_matrix[0], train_matrix[2]), "пропуск заполните частой категорией"
        unseen = _dense(pipe.transform(pd.DataFrame({"zone": ["север"]})))
        assert unseen.shape == (1, 2)
        assert np.all(unseen == 0), "новая категория не должна вызывать ошибку"
    return _check(2, "категориальный Pipeline", candidate, checks)


def test_task3(candidate):
    def checks(fn):
        prep = fn(["age", "income"], ["zone"])
        assert isinstance(prep, ColumnTransformer), "верните ColumnTransformer"
        train = pd.DataFrame({
            "age": [20.0, 40.0, np.nan, 30.0],
            "income": [10.0, 20.0, 30.0, 40.0],
            "zone": ["центр", "юг", np.nan, "центр"],
            "id": [100, 101, 102, 103],
        })
        result = _dense(prep.fit_transform(train))
        assert result.shape == (4, 4), "две числовые и две one-hot колонки; id не нужен"
        assert np.isfinite(result).all()
        test = pd.DataFrame({"age": [25.0], "income": [50.0], "zone": ["север"], "id": [999]})
        assert _dense(prep.transform(test)).shape == (1, 4)
    return _check(3, "ColumnTransformer", candidate, checks)


def test_task4(candidate):
    def checks(fn):
        pipe = fn(["x"], ["zone"], 0.7)
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps.get("prep"), ColumnTransformer), "назовите подготовку prep"
        assert isinstance(pipe.named_steps.get("model"), Ridge), "последний шаг — Ridge с именем model"
        assert np.isclose(pipe.named_steps["model"].alpha, 0.7)
        x = np.linspace(-3, 3, 60)
        zone = np.where(np.arange(60) % 2, "A", "B")
        X = pd.DataFrame({"x": x, "zone": zone})
        y = 4 * x + 2 * (zone == "A") + 5
        pipe.fit(X, y)
        error = mean_absolute_error(y, pipe.predict(X))
        assert error < 0.5, f"модель должна выучить простую зависимость; MAE={error:.3f}"
        unseen = pipe.predict(pd.DataFrame({"x": [0.2], "zone": ["C"]}))
        assert unseen.shape == (1,) and np.isfinite(unseen).all()
    return _check(4, "регрессионный Pipeline", candidate, checks)


def test_task5(candidate):
    def checks(fn):
        pipe = fn(["signal"], ["zone"], 0.8)
        assert isinstance(pipe, Pipeline)
        model = pipe.named_steps.get("model")
        assert isinstance(model, LogisticRegression), "последний шаг — LogisticRegression"
        assert np.isclose(model.C, 0.8)
        signal = np.linspace(-3, 3, 50)
        X = pd.DataFrame({"signal": signal, "zone": np.where(np.arange(50) % 2, "A", "B")})
        y = (signal > 0).astype(int)
        pipe.fit(X, y)
        probabilities = pipe.predict_proba(X)[:, 1]
        assert probabilities.shape == (50,)
        assert np.all((0 <= probabilities) & (probabilities <= 1))
        assert roc_auc_score(y, probabilities) > 0.95
        assert np.isfinite(pipe.predict_proba(pd.DataFrame({"signal": [1.0], "zone": ["C"]}))).all()
    return _check(5, "классификационный Pipeline", candidate, checks)


def test_task6(candidate):
    def checks(fn):
        train = pd.DataFrame({"x": [1.0, 3.0, np.nan]})
        valid = pd.DataFrame({"x": [1000.0, np.nan]})
        result = fn(train, valid)
        assert isinstance(result, tuple) and len(result) == 3, "верните (pipeline, train_matrix, valid_matrix)"
        pipe, train_matrix, valid_matrix = result
        assert isinstance(pipe, Pipeline)
        assert np.isclose(pipe.named_steps["imputer"].statistics_[0], 2.0), (
            "медиану нужно обучать только на train, без validation"
        )
        train_matrix, valid_matrix = _dense(train_matrix), _dense(valid_matrix)
        assert train_matrix.shape == (3, 1) and valid_matrix.shape == (2, 1)
        assert np.isclose(train_matrix.mean(), 0, atol=1e-8)
        assert valid_matrix[0, 0] > 100, "большое validation-значение не должно менять шкалу train"
        assert np.isclose(valid_matrix[1, 0], 0, atol=1e-8), "NaN valid заполняется медианой train"
        assert train.isna().sum().iloc[0] == 1, "не меняйте исходный train на месте"
    return _check(6, "граница train/validation", candidate, checks)


def test_task7(candidate):
    def checks(fn):
        rng = np.random.default_rng(7)
        x = rng.normal(size=55)
        X = pd.DataFrame({"x": x, "zone": np.where(np.arange(55) % 2, "A", "B")})
        y = 3 * x + 1.5 * (X.zone == "A") + rng.normal(0, .3, len(x))
        alphas = [0.01, 1.0, 10.0]
        search = fn(X, y, alphas)
        assert isinstance(search, GridSearchCV), "верните обученный GridSearchCV"
        assert isinstance(search.best_estimator_, Pipeline), "внутри CV должна быть вся цепочка"
        assert search.param_grid["model__alpha"] == alphas, "настройка шага model задаётся через __"
        assert search.scoring == "neg_mean_absolute_error", "используйте MAE с отрицательным знаком"
        assert isinstance(search.cv, KFold) and search.cv.n_splits == 3
        assert search.cv.shuffle and search.cv.random_state == 42, "нужен KFold с seed=42"
        assert search.best_params_["model__alpha"] in alphas
        assert search.predict(X.iloc[:3]).shape == (3,), "refit должен обучить финальную модель"
    return _check(7, "GridSearchCV без утечки", candidate, checks)


def test_task8(candidate):
    def checks(fn):
        day = np.arange(48)
        X = pd.DataFrame({"x": day / 10, "zone": np.where(day % 2, "A", "B")})
        y = 5 + .4 * day + (day % 2)
        scores, splits = fn(X, y)
        scores = np.asarray(scores)
        assert len(scores) == 3 and np.isfinite(scores).all()
        assert np.all(scores >= 0), "верните положительные значения MAE"
        assert len(splits) == 3
        expected = list(TimeSeriesSplit(n_splits=3).split(X))
        for (train_idx, valid_idx), (expected_train, expected_valid) in zip(splits, expected):
            assert max(train_idx) < min(valid_idx), "время: train обязан быть раньше validation"
            assert len(train_idx) and len(valid_idx)
            assert np.array_equal(train_idx, expected_train) and np.array_equal(valid_idx, expected_valid), (
                "используйте именно TimeSeriesSplit(n_splits=3)"
            )
    return _check(8, "TimeSeriesSplit", candidate, checks)


def test_task9(candidate):
    def checks(fn):
        groups = np.repeat(np.arange(16), 4)
        signal = np.tile([-2.0, -1.0, 1.0, 2.0], 16)
        X = pd.DataFrame({"signal": signal, "site": np.where(groups % 2, "A", "B")})
        y = (signal > 0).astype(int)
        scores, splits = fn(X, y, groups)
        scores = np.asarray(scores)
        assert len(scores) == 4 and np.isfinite(scores).all()
        assert np.all((0 <= scores) & (scores <= 1))
        assert scores.mean() > .9, "на этом простом сигнале ожидается высокая AUC"
        assert len(splits) == 4
        for train_idx, valid_idx in splits:
            assert set(groups[train_idx]).isdisjoint(groups[valid_idx]), (
                "все записи одного устройства должны быть в одной части"
            )
    return _check(9, "GroupKFold", candidate, checks)


def test_task10(candidate):
    def checks(fn):
        pipe = fn()
        assert isinstance(pipe, Pipeline), "верните Pipeline"
        assert isinstance(pipe.named_steps.get("prep"), ColumnTransformer)
        assert isinstance(pipe.named_steps.get("model"), LogisticRegression)
        text_branches = [
            (transformer, columns)
            for _, transformer, columns in pipe.named_steps["prep"].transformers
            if isinstance(transformer, TfidfVectorizer)
        ]
        assert len(text_branches) == 1 and text_branches[0][1] == "note", (
            "нужна ветка TfidfVectorizer для колонки note, выбранной строкой"
        )
        notes = ["срочная авария", "обычный осмотр"] * 16
        X = pd.DataFrame({
            # Numerical and categorical columns cannot explain the target:
            # this case checks that the text branch is actually present.
            "temperature": np.full(32, 50.0),
            "site": ["цех", "цех", "склад", "склад"] * 8,
            "note": notes,
        })
        y = np.tile([1, 0], 16)
        pipe.fit(X, y)
        probabilities = pipe.predict_proba(X)[:, 1]
        assert roc_auc_score(y, probabilities) > .95, "модель должна использовать сигнал из текста"
        new = pd.DataFrame({"temperature": [50.0], "site": ["улица"], "note": ["новая фраза"]})
        assert np.isfinite(pipe.predict_proba(new)).all(), "новая категория и фраза не должны ломать predict"
    return _check(10, "таблица и текст", candidate, checks)
