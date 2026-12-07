import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fraud_detection.data import load_dataset, load_raw  # noqa: E402
from fraud_detection.predict import load_model  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return load_raw()


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def model():
    return load_model()


@pytest.fixture(scope="session")
def sample_claims(raw):
    """Two real rows from the dataset: one fraud, one genuine."""
    fraud = raw[raw.fraud_reported == "Y"].iloc[0].to_dict()
    genuine = raw[raw.fraud_reported == "N"].iloc[0].to_dict()
    return fraud, genuine


@pytest.fixture(scope="session")
def quick_run(tmp_path_factory):
    """One small training run shared by the training tests (~10 s)."""
    from fraud_detection.train import run

    out = tmp_path_factory.mktemp("run")
    metrics = run(out_dir=out / "reports", model_path=out / "models" / "model.joblib", quick=True)
    return out, metrics
