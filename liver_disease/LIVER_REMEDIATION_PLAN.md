# Liver Disease Model — Remediation Plan

## 1. Current Project State & Baseline (Phase 0, 1, 3, & Final Remediated State)
- **Repository Root**: `E:\Ahmed\DEPI\Depi Project\MLAIM\MLAIM`
- **Active Git Branch**: `liver-disease-pipeline` (`origin`: `https://github.com/JusT-Git25/Depi_Project.git`; note: `NHA-5-172` is not a configured Git remote in this workspace, and `deliverables/MLAIM_S2*` is not present locally while `MLAIM_S4/S5/S6` contain `[ to fill ]` template placeholders).
- **Authoritative Liver Implementation**: `liver_disease/` package (`src/liver_disease/`, `data/`, `artifacts/`, `scripts/`, `tests/`, `frontend/`, `docs/`) integrated into the shared API via `procura_ml_api.py` (`POST /predict/liver`).
- **Pre-existing Uncommitted Workspace State**: All pre-existing user changes and untracked files (`procura_ml_api.py`, `tests/`, `deliverables/`, `Cardio_Packaging.py`, `COPD_Packaging.py`, `artifacts/*`, etc.) preserved untouched.
- **Verified Raw Dataset (`Indian Liver Patient Dataset (ILPD).csv`)**:
  - SHA-256: `dbb065e6bf2b226b6d9c04f066ddc0b45173861dfb3a4df83f3710d3927ef5de`
  - Dimensions: `583` rows × `11` columns (`10` predictors + `Selector`)
  - Target mapping: `Selector = 1` → Liver Disease (`416`, `71.36%`), `Selector = 2` → No Liver Disease (`167`, `28.64%`)
  - Missing values: `4` cells in `A/G Ratio` (raw indices `209, 241, 253, 312`, all placed in `train.csv`)
  - Duplicates: `13` exact duplicate rows (`0` target conflicts) removed prior to splitting → `570` deduplicated rows (`456` train / `114` test, `0` exact feature overlap).
- **Final Validated Model (`liver_disease/artifacts/models/liver_disease_pipeline.joblib`)**:
  - Model: `SoftVoting_ET_RF_LR` (`VotingClassifier`, soft voting, weights `[2, 1, 1]`, `calibration_method = "none"`, `decision_threshold = 0.57`)
  - **Selection-Bias-Free Nested 5×5 Stratified CV (`X_train`, `n=456`)**: `Fold ROC-AUC = 0.7213 ± 0.0477`, `Pooled OOF ROC-AUC = 0.7167`, `Pooled PR-AUC = 0.8785`, `Brier = 0.1857`, `Log-Loss = 0.5376`, `Uniform ECE = 0.0740`, `Calibration Slope = 0.9407`
  - **Frozen Pipeline 5-Fold OOF (`n=456`)**: `Brier = 0.1770`, `Log-Loss = 0.5166`, `Uniform ECE = 0.0358`, `MCE = 0.1764`, `Calibration Intercept = +0.1016`, `Calibration Slope = 1.0210`
  - **Locked Holdout Test (`n=114`, single-pass) @ `0.57`**: `Acc=0.7281`, `BalAcc=0.6650`, `Prec=0.8049`, `Recall=0.8148`, `Spec=0.5152`, `F1=0.8098`, `ROC-AUC=0.8066`, `PR-AUC=0.9233`, `Brier=0.1571`, `Log-Loss=0.4609`, `ECE=0.0460`, `CM={tn:17, fp:16, fn:15, tp:66}`

## 2. Prioritized Remediation Phases (All In-Scope Phases Completed)
1. **Priority 1 — Optional Dependency Resilience, Test Stability & Portable Paths (`LD-001`, `LD-002`, `LD-007`, `LD-010`, `LD-017`)**: Completed & Verified.
2. **Priority 2 — Leakage, Nested 5×5 CV, Calibration, & Multi-Objective Threshold Audit (`LD-003`, `LD-004`, `LD-006`)**: Completed & Verified (`nested_cv_benchmark.json`, `calibration_and_threshold_report.json`).
3. **Priority 3 — Score Semantics, Physiological Validation, & API Security Hardening (`LD-005`, `LD-008`, `LD-013`)**: Completed & Verified.
4. **Priority 4 — Expanded Test Suite, Parity & Live HTTP Verification (`LD-011`, `LD-015`)**: Completed & Verified (`40 passed, 2 skipped, 0 failed`; all 8 live HTTP checks passed).
5. **Priority 5 — Documentation Sync, Cross-Team Handoffs, & Phase 13 Review (`LD-009`, `LD-012`, `LD-014`, `LD-016`)**: Completed & Verified (in-scope) / Documented as Blocked with handoff specs (out-of-scope cross-team items).

## 3. Scope Boundaries & Protected Components
- **Modified In-Scope**: `liver_disease/` and the 3 root `LIVER_REMEDIATION_*.md` files.
- **Untouched Out-of-Scope**: `Cardio_*.py`, `COPD_*.py`, `production/*` (Diabetes/OCR/Advisor), `procura_ml_api.py`, `deliverables/*.docx`.
