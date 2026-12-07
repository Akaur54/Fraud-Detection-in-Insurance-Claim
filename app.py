"""REST API for the fraud detection model.

    python app.py                       # serves on http://127.0.0.1:5000
    curl -X POST localhost:5000/predict -H 'Content-Type: application/json' \
         -d '{"incident_severity": "Major Damage", "insured_hobbies": "chess"}'
"""
from flask import Flask, jsonify, request

from fraud_detection import __version__
from fraud_detection.predict import DEFAULT_THRESHOLD, load_model, predict_claims

MAX_BATCH = 1000


def create_app(model=None):
    app = Flask(__name__)

    def get_model():
        return model if model is not None else load_model()

    @app.get("/health")
    def health():
        try:
            get_model()
            return jsonify(status="ok", model_loaded=True, version=__version__)
        except FileNotFoundError:
            return jsonify(status="error", model_loaded=False, version=__version__), 503

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify(error="request body must be JSON"), 400
        claims = payload.get("claims", payload) if isinstance(payload, dict) else payload
        if isinstance(claims, list) and len(claims) > MAX_BATCH:
            return jsonify(error=f"at most {MAX_BATCH} claims per request"), 413
        try:
            threshold = float(request.args.get("threshold", DEFAULT_THRESHOLD))
            results = predict_claims(claims, model=get_model(), threshold=threshold)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(predictions=results, threshold=threshold)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
