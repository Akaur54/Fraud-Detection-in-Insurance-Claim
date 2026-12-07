"""Preprocessing and model definitions.

All preprocessing lives inside a scikit-learn Pipeline, so scaling,
imputation and one-hot encoding are learned from the training folds only
(no test-set leakage), and the saved model accepts raw claim records.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import feature_types

RANDOM_STATE = 42


def build_preprocessor(X):
    numeric, categorical = feature_types(X)
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])


def candidate_models():
    """Models compared in the report. Class weights handle the 25% fraud rate
    instead of resampling, so no genuine claims are thrown away."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "SVC": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


# Hyperparameter grids for the two tuned models
LR_PARAM_GRID = {"model__C": [0.03, 0.1, 0.3, 1, 3]}
RF_PARAM_GRID = {
    "model__max_depth": [4, 6, 10, None],
    "model__min_samples_leaf": [1, 3, 5],
    "model__max_features": ["sqrt", 0.3],
}


def make_pipeline(X, model):
    return Pipeline([("preprocess", build_preprocessor(X)), ("model", model)])
