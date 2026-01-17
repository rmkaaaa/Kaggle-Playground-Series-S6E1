import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
SEED = 42


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

TARGET = 'exam_score'
METRIC = 'rmse'


def inputs():
    train, test, sample = map(read, ["train", "test", "sample_submission"])
    for frame in (train, test, sample):
        unique(frame.id)
    if not test.id.equals(sample.id) or train.id.isin(test.id).any():
        raise ValueError("ID mismatch")
    return train, test, sample


def split_target(train, test):
    y = train.pop(TARGET)
    if y.isna().any() or not train.columns.equals(test.columns):
        raise ValueError("Unexpected schema")
    return train.drop(columns="id"), y, test.drop(columns="id")


def encode(x, other):
    x, other = x.copy(), other.copy()
    for col in x.select_dtypes(include="object"):
        levels = sorted(x[col].dropna().unique())
        for frame in (x, other):
            frame[col] = pd.Categorical(frame[col], categories=levels).codes
    return x, other


def enrich(x):
    return x.assign(effort=x.study_hours*x.class_attendance/100, rest=x.sleep_hours*x.study_hours)


def reference():
    if METRIC == "rmse":
        return DummyRegressor()
    return DummyClassifier(strategy="prior")


def tree():
    cls = DecisionTreeRegressor if METRIC == "rmse" else DecisionTreeClassifier
    return cls(max_depth=5, min_samples_leaf=25, random_state=SEED)


def boost():
    cls = HistGradientBoostingRegressor if METRIC == "rmse" else HistGradientBoostingClassifier
    return cls(max_iter=155, max_leaf_nodes=31, l2_regularization=1, random_state=SEED,
               early_stopping=False)


def shallow():
    cls = HistGradientBoostingRegressor if METRIC == "rmse" else HistGradientBoostingClassifier
    return cls(max_iter=220, max_leaf_nodes=12, learning_rate=.07, l2_regularization=6,
               random_state=SEED, early_stopping=False)

MODELS = {"constant": reference, "tree": tree, "boost": boost, "extended": boost, "shallow": shallow}


def predict(name, x, y, other):
    if name == "extended":
        x, other = enrich(x), enrich(other)
    x, other = encode(x, other)
    model = MODELS[name]()
    model.fit(x, y)
    return model.predict(other) if METRIC == "rmse" else model.predict_proba(other)[:, 1]


def score(y, p):
    finite(p)
    return np.sqrt(mean_squared_error(y, p)) if METRIC == "rmse" else roc_auc_score(y, p)


def evaluate(x, y):
    a, b, c, d = train_test_split(x, y, test_size=.2, random_state=SEED,
                                  stratify=None if METRIC == "rmse" else y)
    values = {name: score(d, predict(name, a, c, b)) for name in MODELS}
    return pd.Series(values, name=METRIC)


def select(scores):
    finite(scores)
    return scores.idxmin() if METRIC == "rmse" else scores.idxmax()


def export(sample, p):
    finite(p)
    sample[TARGET] = p
    if sample[TARGET].isna().any():
        raise ValueError("Incomplete predictions")
    sample.to_csv("submission.csv", index=False)


def main():
    train, test, sample = inputs()
    x, y, other = split_target(train, test)
    scores = evaluate(x, y)
    scores.to_csv("scores.csv")
    export(sample, predict(select(scores), x, y, other).clip(0, 100))


if __name__ == "__main__":
    main()
