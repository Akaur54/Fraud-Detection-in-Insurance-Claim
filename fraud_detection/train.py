"""Train, compare and save the fraud detection model.

Usage:
    python -m fraud_detection.train            # full run, writes reports/ and models/
    python -m fraud_detection.train --quick    # small grid, for tests and CI
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV, StratifiedKFold, cross_validate, train_test_split,
)

from .data import DATA_PATH, ROOT, load_dataset  # noqa: E402
from .pipeline import (  # noqa: E402
    LR_PARAM_GRID, RANDOM_STATE, RF_PARAM_GRID, candidate_models, make_pipeline,
)

TEST_SIZE = 0.2
CV_FOLDS = 5
SCORING = {
    "roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1",
    "recall": "recall", "precision": "precision", "accuracy": "accuracy",
}


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def feature_importance(model, top=10):
    names = model.named_steps["preprocess"].get_feature_names_out()
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        weights = estimator.feature_importances_
    else:  # linear model: size of the coefficient on standardized / one-hot inputs
        weights = np.abs(estimator.coef_[0])
    order = np.argsort(weights)[::-1][:top]
    return [{"feature": names[i].split("__", 1)[-1], "importance": float(weights[i])} for i in order]


def run(data_path=DATA_PATH, out_dir=ROOT / "reports", model_path=ROOT / "models" / "fraud_model.joblib",
        quick=False):
    out_dir, model_path = Path(out_dir), Path(model_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=3 if quick else CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Compare candidate models with cross-validation on the training set.
    comparison = {}
    fitted = {}
    models = candidate_models()
    if quick:
        models = {k: models[k] for k in ("Logistic Regression", "Decision Tree")}
    for name, estimator in models.items():
        pipe = make_pipeline(X_train, estimator)
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        comparison[name] = {
            "cv": {k: float(np.mean(scores[f"test_{k}"])) for k in SCORING},
            "test": evaluate(pipe, X_test, y_test),
        }

    # 2. Tune Logistic Regression and Random Forest on the training set only.
    tuned = {
        "Logistic Regression (tuned)": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"model__C": [0.3, 1]} if quick else LR_PARAM_GRID),
        "Random Forest (tuned)": (
            RandomForestClassifier(n_estimators=60 if quick else 300, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1),
            {"model__max_depth": [4, None]} if quick else RF_PARAM_GRID),
    }
    best_params = {}
    for name, (estimator, grid) in tuned.items():
        search = GridSearchCV(make_pipeline(X_train, estimator), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        pipe = search.best_estimator_
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        fitted[name] = pipe
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        comparison[name] = {
            "cv": {k: float(np.mean(scores[f"test_{k}"])) for k in SCORING},
            "test": evaluate(pipe, X_test, y_test),
        }

    # 3. Pick the final model by cross-validated ROC-AUC (never by test score).
    final_name = max(comparison, key=lambda n: (round(comparison[n]["cv"]["roc_auc"], 6), "tuned" in n))
    final = fitted[final_name]

    metrics = {
        "dataset": {
            "rows": int(len(X)), "features_raw": int(X.shape[1]),
            "features_encoded": int(len(final.named_steps["preprocess"].get_feature_names_out())),
            "fraud_rate": float(y.mean()), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        },
        "final_model": final_name,
        "selection_rule": "highest mean cross-validated ROC-AUC on the training set",
        "best_params": best_params,
        "models": comparison,
        "top_features": feature_importance(final),
    }

    joblib.dump(final, model_path, compress=3)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "model_comparison.md").write_text(comparison_table(metrics))
    plot_roc(fitted, final_name, X_test, y_test, out_dir / "roc_curves.png")
    ConfusionMatrixDisplay.from_estimator(final, X_test, y_test, display_labels=["Genuine", "Fraud"],
                                          cmap="Blues").figure_.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close("all")
    return metrics


def comparison_table(metrics):
    rows = ["| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test recall | Test precision "
            "| Test F1 | Test accuracy |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ranked = sorted(metrics["models"].items(), key=lambda kv: -kv[1]["cv"]["roc_auc"])
    for name, m in ranked:
        t = m["test"]
        label = f"**{name}**" if name == metrics["final_model"] else name
        rows.append(f"| {label} | {m['cv']['roc_auc']:.3f} | {t['roc_auc']:.3f} | {t['pr_auc']:.3f} | "
                    f"{t['recall']:.1%} | {t['precision']:.1%} | {t['f1']:.3f} | {t['accuracy']:.1%} |")
    return "\n".join(rows) + "\n"


def plot_roc(fitted, final_name, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, lw=2.5 if name == final_name else 1.2,
                label=f"{name} (AUC = {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on held-out test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--out-dir", default=ROOT / "reports")
    parser.add_argument("--model-path", default=ROOT / "models" / "fraud_model.joblib")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    metrics = run(args.data, args.out_dir, args.model_path, args.quick)
    print(comparison_table(metrics))
    print("Final model:", metrics["final_model"], "| best params:", metrics["best_params"])


if __name__ == "__main__":
    main()
