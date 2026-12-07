"""Load the saved model and score claim records."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .data import DROP_COLUMNS, ROOT, TARGET

MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
DEFAULT_THRESHOLD = 0.5


@lru_cache(maxsize=4)
def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model not found at {path}; run: python -m fraud_detection.train")
    return joblib.load(path)


def required_features(model):
    return list(model.named_steps["preprocess"].feature_names_in_)


def predict_claims(records, model=None, threshold=DEFAULT_THRESHOLD):
    """Score one claim (dict) or many (list of dicts).

    Unknown extra fields are ignored; missing fields are imputed by the model.
    Returns a list of {"fraud_probability": float, "is_fraud": bool}.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if isinstance(records, dict):
        records = [records]
    if not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("expected a claim object or a non-empty list of claim objects")
    model = model or load_model()
    frame = pd.DataFrame(records).drop(columns=[TARGET, *DROP_COLUMNS], errors="ignore")
    frame = frame.reindex(columns=required_features(model))
    proba = model.predict_proba(frame)[:, 1]
    return [{"fraud_probability": round(float(p), 4), "is_fraud": bool(p >= threshold)} for p in proba]
