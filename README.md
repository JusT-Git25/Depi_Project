# Diabetes Risk Screening

LightGBM screening aid trained on the CDC BRFSS diabetes survey (UCI id 891,
`diabetes_data.csv`). Takes either direct survey-style features or raw lab OCR
JSON and returns a calibrated risk score with a screening recommendation.

> **Screening aid only — not a diagnosis.**

## Layout

```
production/                       # pipeline (import as `from production.…`)
  common.py                       # config, splits, calibration + missingness helpers
  train_final.py                  # train + calibrate + package model → artifacts/
  predict.py                      # predict_risk() inference API (NaN-tolerant)
  lab_adapter.py                  # OCR JSON → CDC features (universal lab-name inference)
  pipeline.py                     # end-to-end: report/JSON → risk → advice
  advisor.py                      # AI advice (Claude) with rule-based fallback (en/ar)
  integrations/                   # bridge between lab_ocr and the model bundle
  lab_ocr/                        # FastAPI OCR + review UI + model-spec predictor
    models/diabetes_spec.json     # points the OCR predictor at our bundle
    tests/                        # OCR suite (pytest)
  tests/                          # advisor + integration tests
experiments/                      # benchmarks & analysis (documentation, not deployed)
  main.py                         # LogReg vs RandomForest vs GBDT comparison
  TreeBoosts.py                   # LightGBM vs CatBoost comparison
  analysis.py                     # threshold strategy + SHAP importance
  calibration.py                  # reliability curves + calibrator selection
  Eda.py                          # exploratory analysis + feature ideas
artifacts/                        # diabetes_risk_model.joblib, metrics.json
lab_ocr_sample.json               # OCR contract example 
```

## Setup

Requires **Python 3.12+** (tested on Python 3.12.7 with `requirements.txt`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# OCR also needs the Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki
# AI advice needs a key:  cp production/.env.example production/.env  (never commit .env)
```

## Usage

```bash
# (re)train — LightGBM on full + lab-masked copies, calibrate, package
python -m production.train_final

# end-to-end from OCR JSON or a PDF/image report (add --advice for AI advice)
python -m production.pipeline --json lab_ocr_sample.json --advice --lang ar
python -m production.pipeline --file report.pdf

# OCR web app (upload → review → predict), with optional AI advice
LAB_OCR_MODEL_SPEC=production/lab_ocr/models/diabetes_spec.json python -m production.lab_ocr serve

# inference demos
python -m production.predict
python -m experiments.Eda
python -m experiments.calibration

# tests (OCR mocked, no internet)
python -m pytest production/tests production/lab_ocr/tests -q
```

```python
from production.predict import predict_risk
from production.pipeline import predict_from_lab_json, predict_from_report

# direct 21 CDC features (see predict.py docstring for coding)
predict_risk({"HighBP": 1, "HighChol": 1, ...})

# raw lab OCR JSON, any lab naming/units — see lab_ocr_sample.json
predict_from_lab_json([
    {"test": "Blood Pressure", "value": "138/86", "unit": "mmHg"},
    {"test": "Total Cholesterol", "value": 212, "unit": "mg/dL"},
], advice=True)
```

## Modules

- **OCR (`production.lab_ocr`)** — FastAPI backend + static review UI + CLI. Extracts values
  from PDFs/images (selectable-text PDFs skip OCR), maps test names, requires the user to
  confirm values before predicting, and never converts units silently.
- **Adapter (`production.lab_adapter`)** — universal lab-name inference (aliases + fuzzy match),
  normalization to the CDC feature set with AHA cutoffs, and clinical ADA evaluation of glycemic
  signals (HbA1c / glucose) with diagnostic safety alerts.
- **Bridge (`production.integrations`)** — lets the OCR predictor call the calibrated,
  NaN-tolerant production bundle instead of a plain estimator, incorporating glycemic safety overrides.
- **Advisor (`production.advisor`)** — AI advice (Anthropic Claude, Google Gemini, or OpenAI)
  in English/Arabic, with a rule-based fallback so the app never breaks. It contextualizes risk scores,
  laboratory findings (`lab_signals`), and clinical alerts while preserving privacy.

## Model notes

- **Deduplication & target definition**: Exact duplicate rows (23,899 of 253,680 in
  `diabetes_data.csv`, leaving 229,781 unique rows) are removed before splitting so
  no exact test rows leak into training or calibration. The 3-class `Diabetes_012`
  target is binarized as `Diabetes_012 == 2` (diagnosed diabetes = 1) vs classes `0`
  (no diabetes) and `1` (prediabetes, 4,631 raw rows) grouped as `0`, matching UCI
  `Diabetes_binary`. Prediabetes is assessed separately by the glycemic lab rules
  (HbA1c / glucose), not as a positive class of the survey model.
- Missing-robust: survey-only fields may be `NaN`; LightGBM handles them natively
  (trained with lab-missingness augmentation). Labs-only stress ROC-AUC 0.78 vs
  0.82 full input on deduplicated data — see `artifacts/metrics.json`.
- Binning follows AHA cutoffs as a **single-reading proxy** (sys ≥ 130 or dia ≥ 80 →
  `HighBP=1`; total chol ≥ 200 mg/dL → `HighChol=1`), with a warning that BRFSS
  defines these features as *"ever told by a doctor"*. Weight without an explicit unit
  (`kg` or `lb`) is rejected rather than guessed.
- Glucose/HbA1c are extracted to `lab_signals`. Because the CDC-21 survey model lacks a glucose slot,
  an automated clinical rule layer evaluates glycemic signals against ADA diagnostic thresholds
  (HbA1c ≥ 6.5% or glucose ≥ 126 mg/dL elevates risk to High with immediate clinical testing recommendation).
- Future diseases: add alias groups in `lab_adapter.py` + new model heads;
  `experiments/` stays as the audit trail.

## COPD (CDC BRFSS)

Data: `COPD_dataset.csv` (457,670 rows; 455,496 after dropping unknown/refused targets; 8.1% COPD).
Model inputs after cleaning (6 features): `_AGE80`, `SEXVAR`, `BMI`, `SMOKDAY2`, `EXERANY2`, `GENHLTH`.

Run in this order (all from the repo root):

| # | File | What it does |
|---|---|---|
| 1 | `COPD_EDA_Cleaning.ipynb` | EDA + cleaning in a notebook: missing values (NaN and survey codes 7/9), outliers (BMI capped to 14-60), correlation (`SMOKE100` vs `SMOKDAY2` r = -0.93, so `SMOKE100` is dropped), **duplicates / train-test overlap**, imbalance check (11:1) and comparison of balancing methods. Writes `COPD_clean.csv` + `artifacts/copd_cleaning.json` |
| 2 | `COPD_LazyPredict.ipynb` | Trains ~22 models and ranks them. Gradient boosting wins (LightGBM chosen) |
| 3 | `COPD_GridSearch.py` | `GridSearchCV` for LightGBM (balancing inside each CV fold, folds grouped by profile), saves `artifacts/copd_best_params.json` |
| 4 | `COPD_Packaging.py` | Final model: balanced train, LightGBM, calibration, screening threshold, `predict_risk()` |

`copd_data.py` holds the shared loading / split / balancing helpers. The earlier step-by-step scripts
(`COPD_Eda.py`, `COPD_main.py`, `COPD_Analysis.py`, `COPD_TreeBoosts.py`, `COPD_Feature_Engineering.py`,
`COPD_HyperparameterTuning.py`, `COPD_Calibration.py`) are the **first pass**: they run on the raw CSV with a plain
random split, so do not quote numbers from them.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace COPD_EDA_Cleaning.ipynb   # or open it in VS Code
jupyter nbconvert --to notebook --execute --inplace COPD_LazyPredict.ipynb
python COPD_GridSearch.py        # ~3 min
python COPD_Packaging.py         # saves artifacts/copd_risk_model.joblib + metrics + reliability plot + demo
```

```python
from COPD_Packaging import predict_risk
predict_risk({"_AGE80": 68, "SEXVAR": 2, "BMI": 24, "SMOKE100": 1, "SMOKDAY2": 1,
              "EXERANY2": 2, "GENHLTH": 5})   # coding is documented in the file's docstring
```

### Results (test set of 91,100 people who share no profile with the training data)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (LazyPredict, balanced train) | 0.802 | 0.278 |
| LightGBM, default parameters (LazyPredict) | 0.828 | 0.341 |
| Final: grid-searched LightGBM, balanced + calibrated | **0.829** | **0.343** |

- Calibration: ECE 0.0017 after calibration (0.285 before, because balancing inflates the probabilities);
  mean predicted risk 0.081 vs observed 0.081. Reliability plot: `artifacts/copd_reliability.png`.
- Screening threshold 0.066 (chosen on held-out data for 80% recall): recall 0.81, precision 0.19, flags 35% of people.
  High-risk cutoff 0.30: precision 0.43, flags 6%.

### Data-quality decisions

- **Duplicates:** 32% of rows are exact duplicates, but there is no respondent ID and many profiles contain both COPD and
  non-COPD people, so they are different people with the same answers, not copied records. Dropping them would raise the
  COPD rate from 8.1% to about 11% and make every probability too high. Instead **every split is grouped by profile**
  (identical answers never sit in train and test): 0 shared rows between fit / calibration / test.
  A plain random split put 44.5% of test rows' profiles in train, but those rows were not easier (ROC-AUC 0.813 vs 0.823),
  so the earlier numbers were not inflated. See section 5 of the EDA notebook.
- **Balancing** (random under-sampling) is applied to the training split only and inside each grid-search fold.
  Probabilities are re-calibrated on a split with the natural 8% rate.
- **Missing answers:** up to 2 of the 6 fields may be left out (they are filled with the training median / most frequent
  value and listed in `missing_features`). Age is required. With more missing than that, `predict_risk` returns
  `"Risk Score (%)": None` and `"Category": "Insufficient data"` instead of a number built from guesses.

### What the score means (and does not)

The score is the estimated chance of a **self-reported** COPD diagnosis among US survey respondents with similar answers
(8.1% of respondents reported COPD). It is calibrated to that survey, not to a clinical population, so show users the
`relative_to_average` field (score / 8.1%) or the category rather than presenting it as a personal diagnosis probability.
Screening aid only. COPD is confirmed with spirometry.

### Known limits

- Only 6 survey answers; every model type lands near 0.82-0.83 ROC-AUC, so more accuracy needs more inputs (cough,
  asthma, other chronic conditions), not a different algorithm.
- Trained and tested on one survey (self-reported, US). There is no external validation set, so performance on another
  population (for example Egypt) is unknown.
- The best grid-search `num_leaves` (7) is the smallest value in the grid; a wider grid could shift it slightly.
