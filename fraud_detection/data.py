"""Load and clean the insurance claims dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "insurance_claims.csv"
TARGET = "fraud_reported"

# Identifiers, free text and dates carry no general signal; 'age' and
# 'total_claim_amount' are near-duplicates of months_as_customer and the
# sum of the three claim columns (see correlation analysis in the notebook).
DROP_COLUMNS = [
    "policy_number", "insured_zip", "policy_bind_date", "incident_date",
    "incident_location", "auto_year", "incident_hour_of_the_day",
    "umbrella_limit", "age", "total_claim_amount", "_c39",
]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and turn the dataset's '?' placeholders into NaN."""
    return pd.read_csv(path).replace("?", np.nan)


def clean(df: pd.DataFrame):
    """Split a raw frame into features X and binary target y (1 = fraud)."""
    df = df.copy()
    if TARGET not in df:
        raise KeyError(f"missing target column '{TARGET}'")
    labels = df.pop(TARGET).astype(str).str.strip().str.upper()
    unknown = set(labels) - {"Y", "N"}
    if unknown:
        raise ValueError(f"unexpected target values: {sorted(unknown)}")
    y = (labels == "Y").astype(int).rename(TARGET)
    X = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    return X, y


def load_dataset(path=DATA_PATH):
    return clean(load_raw(path))


def feature_types(X: pd.DataFrame):
    """Return (numeric_columns, categorical_columns)."""
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical
