"""TC-18 to TC-25: training run, saved reports and model quality."""
import json

import joblib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ORIGINAL_NOTEBOOK_AUC = 0.64


def test_tc18_training_writes_all_outputs(quick_run):
    out, _ = quick_run
    for path in ["reports/metrics.json", "reports/model_comparison.md", "reports/roc_curves.png",
                 "reports/confusion_matrix.png", "models/model.joblib"]:
        assert (out / path).stat().st_size > 0, path


def test_tc19_metrics_file_has_expected_fields(quick_run):
    out, _ = quick_run
    metrics = json.loads((out / "reports/metrics.json").read_text())
    assert {"dataset", "final_model", "best_params", "models", "top_features"} <= set(metrics)
    assert metrics["dataset"]["train_rows"] == 800
    assert metrics["dataset"]["test_rows"] == 200


def test_tc20_final_model_has_best_cross_validated_auc(quick_run):
    _, metrics = quick_run
    best_cv = max(m["cv"]["roc_auc"] for m in metrics["models"].values())
    assert metrics["models"][metrics["final_model"]]["cv"]["roc_auc"] == best_cv


def test_tc21_confusion_matrix_adds_up_to_test_set(quick_run):
    _, metrics = quick_run
    cm = metrics["models"][metrics["final_model"]]["test"]["confusion_matrix"]
    assert sum(cm.values()) == 200


def test_tc22_saved_model_reloads_and_predicts(quick_run, dataset):
    out, _ = quick_run
    X, _ = dataset
    reloaded = joblib.load(out / "models/model.joblib")
    assert reloaded.predict_proba(X.head(5)).shape == (5, 2)


def _holdout(dataset):
    X, y = dataset
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def test_tc23_committed_model_auc_above_0_80(model, dataset):
    _, X_test, _, y_test = _holdout(dataset)
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) >= 0.80


def test_tc24_committed_model_beats_original_notebook(model, dataset):
    _, X_test, _, y_test = _holdout(dataset)
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) > ORIGINAL_NOTEBOOK_AUC + 0.1


def test_tc25_committed_model_catches_most_fraud(model, dataset):
    _, X_test, _, y_test = _holdout(dataset)
    caught = (model.predict(X_test)[y_test == 1] == 1).mean()
    assert caught >= 0.60
