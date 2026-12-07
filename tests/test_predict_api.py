"""TC-26 to TC-40: prediction function and Flask REST API."""
import pytest

from app import MAX_BATCH, create_app
from fraud_detection.predict import predict_claims

LOW_RISK = {"incident_severity": "Trivial Damage", "insured_hobbies": "reading"}
HIGH_RISK = {"incident_severity": "Major Damage", "insured_hobbies": "chess"}


# ---------- predict_claims ----------

def test_tc26_single_claim_returns_probability(model, sample_claims):
    [result] = predict_claims(sample_claims[0], model=model)
    assert 0 <= result["fraud_probability"] <= 1
    assert isinstance(result["is_fraud"], bool)


def test_tc27_batch_of_claims(model, sample_claims):
    assert len(predict_claims(list(sample_claims), model=model)) == 2


def test_tc28_high_risk_profile_scores_higher(model):
    low, high = predict_claims([LOW_RISK, HIGH_RISK], model=model)
    assert high["fraud_probability"] > low["fraud_probability"]


def test_tc29_partial_claim_is_imputed(model):
    [result] = predict_claims({"incident_severity": "Major Damage"}, model=model)
    assert 0 <= result["fraud_probability"] <= 1


def test_tc30_extra_fields_and_target_are_ignored(model, sample_claims):
    claim = dict(sample_claims[1])
    with_noise = {**claim, "fraud_reported": "Y", "unknown_field": 123}
    assert predict_claims(claim, model=model) == predict_claims(with_noise, model=model)


@pytest.mark.parametrize("threshold", [0, 1, -0.5, 2])
def test_tc31_invalid_threshold_rejected(model, threshold):
    with pytest.raises(ValueError):
        predict_claims(LOW_RISK, model=model, threshold=threshold)


@pytest.mark.parametrize("bad", [[], "claim", [1, 2], None])
def test_tc32_invalid_input_rejected(model, bad):
    with pytest.raises(ValueError):
        predict_claims(bad, model=model)


def test_tc33_threshold_changes_decision(model, raw):
    claims = raw.head(50).to_dict("records")
    results = predict_claims(claims, model=model)
    claim, p = next((c, r["fraud_probability"]) for c, r in zip(claims, results)
                    if 0.1 < r["fraud_probability"] < 0.9)
    assert predict_claims(claim, model=model, threshold=p - 0.05)[0]["is_fraud"]
    assert not predict_claims(claim, model=model, threshold=p + 0.05)[0]["is_fraud"]


# ---------- REST API ----------

@pytest.fixture
def client(model):
    return create_app(model).test_client()


def test_tc34_health_check(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json()["model_loaded"] is True


def test_tc35_health_reports_missing_model(monkeypatch):
    import app as app_module

    def missing():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(app_module, "load_model", missing)
    assert app_module.create_app().test_client().get("/health").status_code == 503


@pytest.mark.parametrize("body", [HIGH_RISK, [HIGH_RISK, LOW_RISK], {"claims": [HIGH_RISK, LOW_RISK]}])
def test_tc36_predict_accepts_object_list_or_wrapper(client, body):
    res = client.post("/predict", json=body)
    assert res.status_code == 200
    expected = len(body) if isinstance(body, list) else len(body.get("claims", [body]))
    assert len(res.get_json()["predictions"]) == expected


def test_tc37_predict_custom_threshold(client):
    res = client.post("/predict?threshold=0.9", json=LOW_RISK)
    assert res.get_json()["threshold"] == 0.9
    assert res.get_json()["predictions"][0]["is_fraud"] is False


@pytest.mark.parametrize("query", ["threshold=abc", "threshold=1.5"])
def test_tc38_predict_bad_threshold_returns_400(client, query):
    assert client.post(f"/predict?{query}", json=LOW_RISK).status_code == 400


@pytest.mark.parametrize("data", ["not json", ""])
def test_tc39_predict_invalid_body_returns_400(client, data):
    assert client.post("/predict", data=data, content_type="application/json").status_code == 400


def test_tc40_predict_rejects_oversized_batch(client):
    assert client.post("/predict", json=[LOW_RISK] * (MAX_BATCH + 1)).status_code == 413
