"""Regression tests for the lab adapter: units, name matching, and validation."""
import pytest

from production.lab_adapter import _canonical, labs_to_cdc, normalize_labs
from production.pipeline import predict_from_lab_json


def test_weight_and_height_units_are_read_not_guessed():
    # 160 kg / 175 cm -> 52.2 (the old heuristic assumed pounds and gave 23.7)
    out = labs_to_cdc([{"test": "Weight", "value": 160, "unit": "kg"},
                       {"test": "Height", "value": 175, "unit": "cm"}])
    assert out["filled"]["BMI"] == pytest.approx(52.2, abs=0.1)
    assert "kg" in out["provenance"]["weight"] and "cm" in out["provenance"]["height"]

    # 145 lb / 68 in -> 22.0 (the old heuristic treated 145 as kg and 68 as cm)
    out = labs_to_cdc([{"test": "Weight", "value": 145, "unit": "lb"},
                       {"test": "Height", "value": 68, "unit": "in"}])
    assert out["filled"]["BMI"] == pytest.approx(22.0, abs=0.1)


def test_units_glued_to_the_number_are_detected():
    out = labs_to_cdc([{"test": "Weight", "value": "160kg"},
                       {"test": "Height", "value": "175cm"}])
    assert out["filled"]["BMI"] == pytest.approx(52.2, abs=0.1)


def test_feet_inches_height_is_parsed():
    out = labs_to_cdc([{"test": "Weight", "value": 160, "unit": "lb"},
                       {"test": "Height", "value": "5'9\""}])
    assert out["filled"]["BMI"] == pytest.approx(23.6, abs=0.2)


def test_mmol_conversions_are_recorded_in_provenance():
    norm = normalize_labs([{"test": "Total Cholesterol", "value": 5.2, "unit": "mmol/L"}])
    assert norm["canonical"]["total_chol"] == pytest.approx(201.1, abs=0.5)
    assert "mmol/L" in norm["provenance"]["total_chol"]

    norm = normalize_labs([{"test": "Fasting Glucose", "value": 7.0, "unit": "mmol/L"}])
    assert norm["canonical"]["glucose_fasting"] == pytest.approx(126.1, abs=0.5)
    assert "mmol/L" in norm["provenance"]["glucose_fasting"]


@pytest.mark.parametrize("name", [
    "Vitamin D",             # "mi" must not match inside "vitamin"
    "Cholesterol/HDL Ratio",  # a ratio is not total cholesterol
    "Non-HDL Cholesterol",    # not HDL
    "Hemoglobin",             # not HbA1c
])
def test_ambiguous_names_stay_unknown(name):
    assert _canonical(name) == (None, False)


def test_safe_aliases_still_match():
    assert _canonical("LDL-C (calculated)")[0] == "ldl"
    assert _canonical("Blood Pressure")[0] == "bp"
    assert _canonical("HbA1c")[0] == "hba1c"


def test_implausible_bp_and_lipids_are_ignored_not_fabricated():
    out = labs_to_cdc([{"test": "Blood Pressure", "value": "1380/860"}])
    assert "HighBP" not in out["filled"]
    assert any("physiological bounds" in w for w in out["warnings"])

    out = labs_to_cdc([{"test": "Total Cholesterol", "value": 9000, "unit": "mg/dL"}])
    assert "HighChol" not in out["filled"]
    assert any("physiological bounds" in w for w in out["warnings"])


def test_binary_fields_never_exceed_one():
    out = labs_to_cdc([{"test": "Smoker", "value": "2 packs/day"}])
    assert out["filled"]["Smoker"] == 1.0
    assert "derived" in out["provenance"]["smoker"]

    out = labs_to_cdc([{"test": "Smoker", "value": 2}])
    assert "Smoker" not in out["filled"]
    assert any("not a valid" in w for w in out["warnings"])

    out = labs_to_cdc({"Smoker": 2})  # direct CDC passthrough path too
    assert "Smoker" not in out["filled"]
    assert any("not a valid" in w for w in out["warnings"])


def test_implausible_bmi_does_not_crash_the_pipeline():
    out = predict_from_lab_json([{"test": "BMI", "value": 500}])
    assert out["status"] == "insufficient_data"
    assert out["needs_recheck"] is True
    assert any("physiological bounds" in w for w in out["adapter_warnings"])


def test_unitless_weight_and_ambiguous_height_are_not_guessed():
    out = labs_to_cdc([{"test": "Weight", "value": 140},
                       {"test": "Height", "value": 67}])
    assert "BMI" not in out["filled"]
    assert any("Weight" in w and "no stated unit" in w for w in out["warnings"])
    assert any("Height" in w and "no stated unit" in w for w in out["warnings"])


def test_unit_in_test_name_is_detected():
    out = labs_to_cdc([{"test": "Weight (kg)", "value": 70},
                       {"test": "Height (cm)", "value": 175}])
    assert out["filled"]["BMI"] == pytest.approx(22.9, abs=0.1)

    out_imp = labs_to_cdc([{"test": "Weight (lbs)", "value": 140},
                           {"test": "Height (in)", "value": 67}])
    assert out_imp["filled"]["BMI"] == pytest.approx(21.9, abs=0.1)


def test_single_reading_bp_and_chol_emit_brfss_proxy_warnings():
    out = labs_to_cdc([{"test": "Blood Pressure", "value": "140/90", "unit": "mmHg"},
                       {"test": "Total Cholesterol", "value": 240, "unit": "mg/dL"}])
    assert out["filled"]["HighBP"] == 1.0
    assert out["filled"]["HighChol"] == 1.0
    assert "single-reading proxy" in out["provenance"]["HighBP"]
    assert "single-reading proxy" in out["provenance"]["HighChol"]
    assert any("ever told by a doctor" in w and "HighBP" in w for w in out["warnings"])
    assert any("ever told by a doctor" in w and "HighChol" in w for w in out["warnings"])


def test_diabetes_data_deduplication():
    from production.common import CSV_PATH, load_data

    if not CSV_PATH.exists():
        pytest.skip("diabetes_data.csv not present")
    X_dedup, y_dedup = load_data(deduplicate=True)
    X_raw, _ = load_data(deduplicate=False)
    assert len(X_raw) - len(X_dedup) == 23899
    assert len(y_dedup) == len(X_dedup)
