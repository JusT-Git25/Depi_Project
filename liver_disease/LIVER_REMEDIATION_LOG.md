# Liver Disease Model — Remediation Log

---

## Session 1 — Phase 0, Phase 1, & Phase 3 Baseline Establishment (2026-12-05)

- **Issue IDs**: Baseline / `LD-001` through `LD-016`
- **Files Modified**: Created `LIVER_REMEDIATION_TRACKER.md`, `LIVER_REMEDIATION_PLAN.md`, `LIVER_REMEDIATION_LOG.md`.
- **Reason for Modification**: Establish repository safety baseline, complete Phase 1 audit, reproduce baseline metrics, and initialize persistent tracking.
- **Tests / Checks Executed**: `git status`, `git branch -a`, `git remote -v`, `pytest liver_disease/tests -v` (failed collection on missing `shap`), `pytest tests/test_procura_ml_api.py -v` (failed collection on missing `catboost`), direct SHA-256 & holdout/OOF reproduction.
- **Results**: Reproduced baseline `SoftVoting_ET_RF_LR` holdout metrics @0.57 (`ROC-AUC=0.8066`, `PR-AUC=0.9233`, `Recall=0.8148`, `Spec=0.5152`, `Brier=0.1571`). Identified `production/` (`_probability_distribution()`, `advisor.py` LLM privacy, `clinical_rules.py` Diabetes rules) and `procura_ml_api.py` (no auth) as out-of-scope cross-team items.

---

## Session 2 — Optional-Dependency Resilience, Portable Paths, & TestClient Hang Fix (2026-12-05)

- **Issue IDs**: `LD-001`, `LD-002`, `LD-007` (code), `LD-010`, `LD-017`
- **Files Modified**:
  - `liver_disease/src/liver_disease/models/explain.py`
  - `liver_disease/src/liver_disease/models/predict.py`
  - `liver_disease/src/liver_disease/data/preprocessing.py`
  - `liver_disease/src/liver_disease/data/loader.py`
  - `liver_disease/src/liver_disease/models/benchmark.py`
  - `liver_disease/src/liver_disease/models/evaluate.py`
  - `liver_disease/src/liver_disease/models/train.py`
  - `liver_disease/src/liver_disease/utils/logging_config.py`
  - `liver_disease/tests/conftest.py`, `test_api.py`, `test_model.py`, `test_predictions.py`, `test_preprocessing.py`
- **Reason for Modification**: Guard optional dependencies (`shap`, `imbalanced-learn`, `catboost`, `lightgbm`, `xgboost`), replace host-specific paths with relative paths, fix `TestClient` `BlockingPortal` hang caused by `logging.basicConfig(force=True)` + 10× portal churn, and add a 30s `faulthandler` per-test timeout watchdog.
- **Tests Executed**:
  - `pytest liver_disease/tests/test_api.py::test_health_and_swagger_docs -vv` → `1 passed in 1.08s` (exit `0`).
  - `pytest liver_disease/tests -v` (2 consecutive runs) → `28 passed, 2 skipped, 0 failed in 5.10s / 5.19s` (exit `0`).

---

## Session 3 — Nested 5×5 CV Audit, Calibration Diagnostics, & Multi-Objective Thresholds (2026-12-05)

- **Issue IDs**: `LD-003`, `LD-004`, `LD-006`, `LD-007` (reports)
- **Files Modified / Created**:
  - `liver_disease/src/liver_disease/models/evaluate.py` (added `compute_calibration_diagnostics`, `evaluate_threshold_objectives`, `save_oof_and_test_calibration_plot`)
  - `liver_disease/src/liver_disease/models/train.py` (added `run_nested_cv_audit`, fixed `CalibratedClassifierCV` to use shuffled `StratifiedKFold`)
  - `liver_disease/scripts/run_remediation_audit.py` (new)
  - Regenerated/created `liver_disease/artifacts/reports/data_audit_report.json`, `nested_cv_benchmark.json`, `calibration_and_threshold_report.json`, `final_evaluation_report.json`, `figures/oof_and_test_calibration_curve.png`, `liver_disease/artifacts/models/model_metadata.json`.
- **Reason for Modification**: Quantify unbiased generalization via Nested 5×5 Stratified CV (`X_train` only), compute full calibration diagnostics (ECE, MCE, Log-Loss, slope, intercept), evaluate multi-objective OOF thresholds, and scrub author local paths from saved reports.
- **Command & Results**:
  - Executed `liver_disease/scripts/run_remediation_audit.py` (exit `0`):
    - Nested 5×5 CV: `SoftVoting_ET_RF_LR` achieved `Fold ROC-AUC = 0.7213 ± 0.0477`, `Pooled OOF ROC-AUC = 0.7167`, `Pooled PR-AUC = 0.8785`, `Brier = 0.1857`, `ECE = 0.0740`, `Slope = 0.9407` vs `LogisticRegression` (`Fold ROC = 0.7242`, `Brier = 0.2062`, `ECE = 0.1466`). `SoftVoting_ET_RF_LR_Sigmoid` improved Nested Brier by only `0.0035` (`0.1822`) and `Isotonic` overfit (`Slope = 0.556`). Retention criteria passed (`replan_needed=False`); frozen `liver_disease_pipeline.joblib` preserved.
    - Frozen pipeline 5-fold OOF (`n=456`): `Brier=0.1770`, `LogLoss=0.5166`, `ECE=0.0358`, `MCE=0.1764`, `Slope=1.0210`. Holdout Test (`n=114`): `Brier=0.1571`, `LogLoss=0.4609`, `ECE=0.0460`, `Slope=1.3467`.
    - Threshold `0.57` justified against `0.50`, `youden_j` (`0.77`), `max_f1` (`0.15` degenerate), and `high_sensitivity` (`0.48`).

---

## Session 4 — Score Semantics, Physiological Validation, API Security, Parity Tests, & Documentation Sync (2026-12-05)

- **Issue IDs**: `LD-005`, `LD-008`, `LD-011`, `LD-013`, `LD-015`, `LD-016`
- **Files Modified / Created**:
  - `liver_disease/src/liver_disease/config.py`, `api/schemas.py`, `api/security.py`, `api/main.py`, `api/routes.py`, `models/predict.py`, `liver_disease/.env.example`
  - `liver_disease/tests/test_leakage_and_calibration.py` (new), `liver_disease/tests/test_api_parity_and_security.py` (new)
  - `liver_disease/scripts/verify_live_api.py`
  - `liver_disease/docs/reports/CALIBRATION_AND_THRESHOLD_REPORT.md` (new)
  - `liver_disease/README.md`, `docs/reports/MODEL_CARD.md`, `docs/reports/EXPERIMENT_REPORT.md`, `docs/api/API_DOCUMENTATION.md`, `docs/integration/BACKEND_INTEGRATION_GUIDE.md`, `docs/deployment/DEPLOYMENT_GUIDE.md`
  - Updated `LIVER_REMEDIATION_TRACKER.md`, `LIVER_REMEDIATION_PLAN.md`, `LIVER_REMEDIATION_LOG.md`.
- **Tests Executed**:
  - `pytest liver_disease/tests -v` → `40 passed, 2 skipped, 0 failed in 11.40s` (exit `0`).
  - `python liver_disease/scripts/verify_live_api.py` → all 8 live HTTP checks passed (exit `0`).
- **Remaining Concerns**: Out-of-scope cross-team items `LD-009` (`production/integrations/production_bundle.py::_probability_distribution()`), `LD-012` (`production/advisor.py` unconsented LLM calls), `LD-014` (`procura_ml_api.py` unauthenticated shared endpoints), `deliverables/MLAIM_S4/S5/S6` `[ to fill ]` placeholders, missing `S2`, and `NHA-5-172` remote availability remain documented for team/owner follow-up.


---

## Session 5: Final Independent Verification & UI Display Fix

### Objective
Execute a final independent verification pass covering Git scope, Nested CV calibration & OOF threshold reproduction, physiological validation justification, frontend/backend `probability` display semantics, artifact presence, and full post-edit verification runs.

### Independent Findings & Final Targeted Fixes
1. **Frontend Discrepancy Identified & Fixed (`LD-018`)**:
   - `liver_disease/frontend/app.py` was still displaying `data['probability'] * 100` with a `%` gauge under `"Model Probability Score"` and failed on `/explain` HTTP `501`.
   - Updated `_build_probability_gauge` and the Tab 1 prediction view in `liver_disease/frontend/app.py` to prefer `model_score` on a `0.00–1.00` relative scale (`"Relative Model Score (Uncalibrated)"`), display `score_type`, `is_clinically_calibrated`, and `prevalence_note`, and fall back automatically from `/explain` HTTP `501` to `/predict`.
2. **API Documentation Updated (`liver_disease/docs/api/API_DOCUMENTATION.md`)**:
   - Added **Frontend Display Semantics Requirement** (mandating `model_score` on `0.00–1.00`, forbidding clinical `%` probability misrepresentation, and requiring `/explain` `501` fallback).
   - Added **Physiological Validation Assumptions & Units** (`direct_bilirubin <= total_bilirubin` in `mg/dL`, `albumin <= total_proteins` in `g/dL`, noting `3` historical 2012 ILPD rows `[246, 261, 279]` with `DB > TB`).
3. **Independent Verification Summary**:
   - Nested 5×5 CV (`X_train`, `n=456`) confirmed `SoftVoting_ET_RF_LR_Sigmoid` improved calibration (`Brier=0.1822`, `ECE=0.0487`, `Slope=0.9729`) over uncalibrated `SoftVoting_ET_RF_LR` (`Brier=0.1857`, `ECE=0.0740`, `Slope=0.9407`) without touching test data.
   - Independently reproduced `0.57` decision threshold exclusively from `train.csv` OOF predictions (`min_specificity=0.50`, `recall_sensitivity=0.76`, `specificity=0.5038`, `precision=0.7917`, `f1_score=0.7755`, `balanced_accuracy=0.6319`, `fn=78`, `fp=65`, `utility=0.7677`).
   - Confirmed untouched `liver_disease_pipeline.joblib` internally still holds historical `dataset_info.provenance.path` (sanitized at runtime by `_sanitize_dataset_info()`); all 5 JSON reports have zero host-path leakage.

### Final Verification Output
- `py_compile liver_disease/frontend/app.py`: Exit `0` (`PY_COMPILE_OK`).
- `pytest liver_disease/tests -v`: `40 passed, 2 skipped` (`11.50s`, Exit `0`).
- `liver_disease/scripts/verify_live_api.py`: `8/8` checks passed (Exit `0`).
