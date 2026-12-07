# Test Cases

**55 automated tests** (numbered test cases TC-01 to TC-40; some run on several inputs, marked ×N) with **93% code coverage**. They run on every push and pull request (`.github/workflows/ci.yml`).

```bash
pip install -r requirements-dev.txt
pytest --cov
```

## Data loading & cleaning: `tests/test_data.py`
| ID | Test case | Expected |
|---|---|---|
| TC-01 | Dataset size | 1,000 claims |
| TC-02 | Target values | only `Y` / `N` |
| TC-03 | Fraud rate | 247 frauds (24.7%) |
| TC-04 | `?` placeholders | converted to missing values |
| TC-05 | IDs, dates, redundant columns | dropped; target not in features |
| TC-06 | Feature types | 11 numeric, 17 categorical |
| TC-07 | Key fraud signals kept | `incident_severity`, `insured_hobbies`, `collision_type` present |
| TC-08 | Missing target column | `KeyError` |
| TC-09 | Unexpected label (e.g. "maybe") | `ValueError` |

## Preprocessing & models: `tests/test_pipeline.py`
| ID | Test case | Expected |
|---|---|---|
| TC-10 | All categoricals encoded | 156 model inputs (fixes the notebook bug that dropped them) |
| TC-11 | Missing values | none after preprocessing |
| TC-12 | Unseen category (e.g. "Tesla") | no crash |
| TC-13 | Scaler fitted on training data only | no test-set leakage |
| TC-14 | Train/test rows | no overlap |
| TC-15 | Stratified split | fraud rate within 1 point in train and test |
| TC-16 | Every candidate model (×6) | trains and returns probabilities in [0, 1] |
| TC-17 | Class imbalance | handled by class weights, no rows dropped |

## Training & model quality: `tests/test_train.py`
| ID | Test case | Expected |
|---|---|---|
| TC-18 | Training outputs | metrics.json, comparison table, ROC and confusion-matrix charts, model file |
| TC-19 | Metrics file | all fields; 800 train / 200 test rows |
| TC-20 | Model selection | final model has the best cross-validated ROC-AUC |
| TC-21 | Confusion matrix | adds up to 200 test claims |
| TC-22 | Saved model | reloads and predicts |
| TC-23 | Quality gate: ROC-AUC | ≥ 0.80 on held-out test set |
| TC-24 | Quality gate: improvement | beats the original notebook (0.64) by more than 0.10 |
| TC-25 | Quality gate: recall | catches ≥ 60% of fraudulent claims |

## Prediction & REST API: `tests/test_predict_api.py`
| ID | Test case | Expected |
|---|---|---|
| TC-26 | Single claim | probability in [0, 1] + boolean flag |
| TC-27 | Batch of claims | one result per claim |
| TC-28 | Risk ordering | "Major Damage + chess" scores higher than "Trivial Damage + reading" |
| TC-29 | Partial claim | missing fields imputed |
| TC-30 | Extra fields / target in input | ignored, same result |
| TC-31 | Invalid threshold (×4) | 0, 1, −0.5, 2 rejected |
| TC-32 | Invalid input (×4) | empty list, string, numbers, `None` rejected |
| TC-33 | Threshold changes decision | flag flips around the claim's probability |
| TC-34 | `GET /health` | 200, model loaded |
| TC-35 | `GET /health` without model | 503 |
| TC-36 | `POST /predict` formats (×3) | object, list, `{"claims": [...]}` |
| TC-37 | Custom threshold | `?threshold=0.9` applied |
| TC-38 | Bad threshold (×2) | 400 |
| TC-39 | Invalid / empty body (×2) | 400 |
| TC-40 | More than 1,000 claims | 413 |
