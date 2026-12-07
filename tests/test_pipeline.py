"""TC-10 to TC-17: preprocessing pipeline and model definitions."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from fraud_detection.pipeline import build_preprocessor, candidate_models, make_pipeline


@pytest.fixture(scope="module")
def split(dataset):
    X, y = dataset
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def test_tc10_all_categorical_features_are_encoded(dataset):
    X, _ = dataset
    encoded = build_preprocessor(X).fit_transform(X)
    assert encoded.shape == (1000, 156)  # 11 numeric + 145 one-hot columns


def test_tc11_no_missing_values_after_preprocessing(dataset):
    X, _ = dataset
    encoded = build_preprocessor(X).fit_transform(X)
    dense = encoded.toarray() if hasattr(encoded, "toarray") else encoded
    assert not np.isnan(dense).any()


def test_tc12_unseen_category_does_not_crash(split):
    X_train, X_test, _, _ = split
    pre = build_preprocessor(X_train).fit(X_train)
    odd = X_test.head(1).copy()
    odd["auto_make"] = "Tesla"
    assert pre.transform(odd).shape[0] == 1


def test_tc13_scaler_learns_from_training_data_only(split):
    X_train, X_test, _, _ = split
    pre = build_preprocessor(X_train).fit(X_train)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(X_train["months_as_customer"].mean())
    assert scaler.mean_[0] != pytest.approx(pd.concat([X_train, X_test])["months_as_customer"].mean())


def test_tc14_train_and_test_rows_do_not_overlap(split):
    X_train, X_test, _, _ = split
    assert not set(X_train.index) & set(X_test.index)


def test_tc15_split_keeps_fraud_rate(split):
    _, _, y_train, y_test = split
    assert abs(y_train.mean() - y_test.mean()) < 0.01


@pytest.mark.parametrize("name", list(candidate_models()))
def test_tc16_every_candidate_trains_and_outputs_probabilities(split, name):
    X_train, X_test, y_train, _ = split
    pipe = make_pipeline(X_train, candidate_models()[name]).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_tc17_imbalance_handled_without_dropping_rows():
    weighted = [n for n, m in candidate_models().items() if m.get_params().get("class_weight") == "balanced"]
    assert {"Logistic Regression", "SVC", "Decision Tree", "Random Forest"} <= set(weighted)
