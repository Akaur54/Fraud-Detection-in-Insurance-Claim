# 🕵️‍♂️ Fraud Detection in Insurance Claims

![CI](https://github.com/Akaur54/Fraud-Detection-in-Insurance-Claim/actions/workflows/ci.yml/badge.svg)

A machine learning system that flags likely fraudulent auto-insurance claims. It includes a reproducible scikit-learn training pipeline, a comparison of 6 models, a Flask REST API for scoring claims, 55 automated tests and GitHub Actions CI.

## 📊 Results at a glance

| Metric (held-out test set, 200 claims) | Original notebook | This version |
|---|---:|---:|
| ROC-AUC | 0.64 | **0.82** (0.87 cross-validated) |
| Accuracy | 60% | **82.5%** |
| Fraud caught (recall) | 57% | **69%** (34 of 49 frauds) |
| Genuine claims kept for training | 247 of 753 | **all 753** |
| Features used | 11 | **28** (156 after encoding) |

## 📌 Overview
Insurance fraud costs insurers billions every year, and rule-based checks miss many cases or raise too many false alarms. This project learns fraud patterns from 1,000 historical claims (24.7% fraudulent) and gives every new claim a fraud probability, so investigators can review the riskiest claims first.

## 🔧 What changed from the original notebook
The first version (`ML project.ipynb`, kept for reference) had three problems that held the model back at ROC-AUC 0.64:

1. **All 17 categorical features were dropped.** The notebook built one-hot columns with `pd.get_dummies` but never joined them back, so the model only saw 11 numeric columns. It never saw the strongest fraud signals: incident severity and the insured person's hobbies.
2. **506 of 753 genuine claims were thrown away.** Balancing resampled the classes down to 247 each (with duplicates) instead of weighting them.
3. **Test data leaked into training.** Scaling and resampling ran before the train/test split, so duplicated rows could land in both sets.

The new pipeline fixes all three. Encoding and scaling run inside a scikit-learn `Pipeline`, so they are learned from training folds only. Class weights handle the imbalance, and a stratified 80/20 split plus 5-fold cross-validation gives honest scores.

## 🛠️ Methodology
1. **Cleaning:** replace `?` placeholders with missing values; drop IDs, dates, free text and 2 redundant columns (`age` is near-identical to `months_as_customer`; `total_claim_amount` is the sum of the three claim columns).
2. **Preprocessing:** median/constant imputation, standard scaling for 11 numeric features, one-hot encoding for 17 categorical features (156 model inputs).
3. **Model comparison:** 6 models with 5-fold stratified cross-validation, scored on ROC-AUC, PR-AUC, recall, precision, F1 and accuracy.
4. **Tuning:** grid search for Logistic Regression (C) and Random Forest (depth, leaf size, features per split).
5. **Selection:** the final model is the one with the highest **cross-validated** ROC-AUC. The test set is only used once, for the final report.

## 📈 Model comparison
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test recall | Test precision | Test F1 | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (tuned, final)** | 0.873 | 0.821 | 0.526 | 69.4% | 63.0% | 0.660 | 82.5% |
| Random Forest (tuned) | 0.862 | 0.834 | 0.589 | 65.3% | 64.0% | 0.646 | 82.5% |
| Gradient Boosting | 0.860 | 0.828 | 0.564 | 53.1% | 59.1% | 0.559 | 79.5% |
| Random Forest | 0.859 | 0.832 | 0.548 | 30.6% | 57.7% | 0.400 | 77.5% |
| SVC | 0.834 | 0.854 | 0.581 | 53.1% | 65.0% | 0.584 | 81.5% |
| Decision Tree | 0.816 | 0.783 | 0.557 | 77.6% | 62.3% | 0.691 | 83.0% |
| KNN | 0.700 | 0.649 | 0.369 | 4.1% | 50.0% | 0.075 | 75.5% |

Logistic Regression was chosen because it has the best cross-validated score, and it is easy to explain to an investigator. On the test set it flags 54 claims, and 34 of them are real fraud. It misses 15 of 49 frauds.

![ROC curves](reports/roc_curves.png)
![Confusion matrix](reports/confusion_matrix.png)

**Strongest fraud signals:** hobbies of *chess* or *cross-fit*, and *Major Damage* incidents. Full numbers are in [`reports/metrics.json`](reports/metrics.json).

## 🚀 Quick start
```bash
pip install -r requirements.txt

# Retrain, compare models and regenerate reports/ and models/
python -m fraud_detection.train

# Serve the model
python app.py
curl -X POST "http://127.0.0.1:5000/predict" -H "Content-Type: application/json" \
     -d '{"incident_severity": "Major Damage", "insured_hobbies": "chess", "total_claim_amount": 71000}'
# {"predictions":[{"fraud_probability":0.998,"is_fraud":true}],"threshold":0.5}
```

### API
| Endpoint | Description |
|---|---|
| `GET /health` | Model status and version |
| `POST /predict` | Score one claim (`{...}`), a list (`[{...}, ...]`) or `{"claims": [...]}`, up to 1,000 per request. Missing fields are imputed and unknown fields are ignored. Optional `?threshold=0.3` trades precision for recall. |

## 🧪 Testing & CI
**55 automated tests** with **93% code coverage**. The test cases are numbered TC-01 to TC-40, and some run on several inputs. The full list is in [TEST_CASES.md](TEST_CASES.md).

| Area | Tests cover |
|---|---|
| Data | row count, labels, fraud rate, `?` handling, dropped columns, input errors |
| Pipeline | all 156 encoded features, no missing values, unseen categories, **no train/test leakage**, stratified split, every model trains |
| Training | all reports written, best-CV model chosen, saved model reloads |
| Quality gates | test ROC-AUC ≥ 0.80, beats the original notebook by 0.10+, catches ≥ 60% of fraud |
| Prediction & API | single/batch scoring, risk ordering, thresholds, invalid input (400), missing model (503), oversized batch (413) |

```bash
pip install -r requirements-dev.txt
pytest --cov
```

**GitHub Actions**
- **`ci.yml`** runs lint and all tests on every push and pull request. It posts a table of passed, failed and coverage numbers as a comment on each pull request.
- **`claude-code-review.yml`** has Claude review each pull request with inline comments. **Setup:** add a repository secret named `ANTHROPIC_API_KEY` (Settings → Secrets and variables → Actions). It starts working after this workflow is merged into `main`.

## 🗂️ Project structure
```
fraud_detection/   data.py (load & clean) · pipeline.py (preprocessing & models) · train.py · predict.py
app.py             Flask REST API
tests/             55 pytest tests
reports/           metrics.json, model_comparison.md, ROC and confusion-matrix charts
models/            trained model (fraud_model.joblib)
ML project.ipynb   original exploratory notebook
```

## 🖥️ Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Flask · pytest · GitHub Actions · Jupyter

## ⚠️ Limitations & next steps
- The dataset is small (1,000 claims, 247 frauds), so test scores move a few points depending on the split; the cross-validated score is the more stable number.
- Precision is 63%, so about 1 in 3 flagged claims is genuine. Tune the threshold to the cost of an investigation compared with a missed fraud.
- Next: calibrate probabilities, explain individual predictions with SHAP, and monitor drift on new claims.

---
💡 **Preventing fraud with data-driven, tested machine learning.** 🚀
