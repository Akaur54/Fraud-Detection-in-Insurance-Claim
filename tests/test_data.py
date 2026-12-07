"""TC-01 to TC-09: dataset loading and cleaning."""
import pandas as pd
import pytest

from fraud_detection.data import DROP_COLUMNS, TARGET, clean, feature_types


def test_tc01_dataset_has_1000_claims(raw):
    assert len(raw) == 1000


def test_tc02_target_only_contains_y_or_n(raw):
    assert set(raw[TARGET].unique()) == {"Y", "N"}


def test_tc03_fraud_rate_is_about_25_percent(dataset):
    _, y = dataset
    assert y.sum() == 247
    assert y.mean() == pytest.approx(0.247)


def test_tc04_question_marks_become_missing(raw):
    assert not (raw == "?").any().any()
    assert raw["collision_type"].isna().sum() > 0


def test_tc05_identifier_and_redundant_columns_dropped(dataset):
    X, _ = dataset
    assert not set(DROP_COLUMNS) & set(X.columns)
    assert TARGET not in X.columns


def test_tc06_feature_counts(dataset):
    X, _ = dataset
    numeric, categorical = feature_types(X)
    assert (len(numeric), len(categorical)) == (11, 17)


def test_tc07_key_fraud_signals_are_kept(dataset):
    # The original notebook lost these when the one-hot columns were never joined back.
    X, _ = dataset
    assert {"incident_severity", "insured_hobbies", "collision_type"} <= set(X.columns)


def test_tc08_missing_target_column_raises():
    with pytest.raises(KeyError):
        clean(pd.DataFrame({"age": [30]}))


def test_tc09_unexpected_target_value_raises():
    with pytest.raises(ValueError, match="unexpected target"):
        clean(pd.DataFrame({TARGET: ["Y", "maybe"]}))
