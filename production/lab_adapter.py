"""Universal lab-OCR -> CDC feature adapter.

Pipeline stage between the OCR JSON and `predict.predict_risk`:

    OCR JSON (any lab's naming) -> canonical labs -> CDC partial vector -> model

Handles:
  * arbitrary key names via alias map + word-boundary / fuzzy matching
  * three JSON shapes: {name: value}, {name: {value, unit}}, [{test, value, unit}]
  * unit-aware conversion (mmol/L, lb/kg, cm/in/ft-m) and "120/80" BP strings
  * AHA cutoffs: HighBP=1 if sys>=130 or dia>=80; HighChol=1 if total>=200 mg/dL
  * physiological plausibility checks: implausible values become *missing*, never fabricated
  * binary CDC fields validated as 0/1 (e.g. "2 packs/day" -> Smoker=1, never 2.0)
  * missing fields -> NaN (never fabricated), with provenance per field

Glucose / HbA1c have NO slot in the current 21-feature CDC model, so they are
surfaced in `lab_signals` and evaluated by `clinical_rules.evaluate_glycemic_signals`.

For the full OCR -> prediction -> advice flow see `production.pipeline`.
"""
from __future__ import annotations

import difflib
import math
import re
from typing import Any

from production.clinical_rules import (
    BOUNDS,
    evaluate_glycemic_signals,
    ifcc_to_ngsp,
    is_plausible,
)

CDC_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# CDC fields that are strictly 0/1.
BINARY_CDC = {
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
}

# AHA-style cutoffs.
SYS_CUTOFF = 130.0
DIA_CUTOFF = 80.0
TOTAL_CHOL_CUTOFF = 200.0  # mg/dL
LDL_FALLBACK_CUTOFF = 130.0  # used only when total cholesterol is absent


def _norm_key(k: str) -> str:
    k = str(k).lower().strip()
    k = re.sub(r"[^a-z0-9]+", " ", k)
    return re.sub(r"\s+", " ", k).strip()


# canonical lab -> known normalized aliases across labs
ALIASES: dict[str, list[str]] = {
    "systolic": ["systolic", "sys", "sbp", "systolic bp", "systolic blood pressure",
                 "bp systolic", "blood pressure systolic", "sys bp"],
    "diastolic": ["diastolic", "dia", "dbp", "diastolic bp", "diastolic blood pressure",
                  "bp diastolic", "blood pressure diastolic", "dias bp"],
    "bp": ["bp", "blood pressure", "b p", "arterial pressure", "bp reading",
           "bloodpressure", "systolic diastolic"],
    "total_chol": ["total cholesterol", "total chol", "cholesterol total",
                   "cholesterol", "chol", "tchol", "tc", "serum cholesterol"],
    "hdl": ["hdl", "hdl cholesterol", "hdl c", "high density lipoprotein"],
    "ldl": ["ldl", "ldl cholesterol", "ldl c", "low density lipoprotein",
            "ldl calculated"],
    "triglycerides": ["triglycerides", "triglyceride", "trig", "tg"],
    "glucose_fasting": ["fasting glucose", "fbs", "fasting blood glucose", "fasting blood sugar",
                        "fasting blood sugar fbs", "fbg", "glucose fasting", "serum fasting glucose"],
    "glucose_random": ["random glucose", "rbs", "random blood glucose", "random blood sugar",
                       "casual glucose", "postprandial glucose", "ppbs", "2h pp", "glucose random"],
    "glucose": ["glucose", "blood glucose", "blood sugar", "serum glucose", "plasma glucose"],
    "hba1c": ["hba1c", "hb a1c", "a1c", "glycated hemoglobin", "glycosylated hemoglobin",
              "hemoglobin a1c"],
    "weight": ["weight", "wt", "body weight", "weight kg", "weight lbs"],
    "height": ["height", "ht", "stature", "height cm"],
    "bmi": ["bmi", "body mass index", "b m i"],
    "age": ["age", "patient age", "years old", "age years"],
    "sex": ["sex", "gender", "patient sex", "male female"],
    "smoker": ["smoker", "smoking", "tobacco", "cigarette", "smoke"],
    "heart": ["heart disease", "heart attack", "mi", "myocardial infarction",
              "coronary", "heartdiseaseorattack"],
    "stroke": ["stroke", "cva", "cerebrovascular"],
}
_ALIAS_LOOKUP = {_norm_key(a): canon for canon, names in ALIASES.items() for a in names}

# Composite lab names that contain a real alias as a substring but mean something
# else entirely. A wrong mapping is worse than an unknown field.
_EXCLUDED_NAME_PATTERNS = ("ratio", "non hdl", "vitamin")


def _word_match(needle: str, haystack: str) -> bool:
    """True when `needle` appears as whole word(s), not inside another word."""
    if not needle:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


def _canonical(name: str) -> tuple[str | None, bool]:
    """Map a raw lab name to canonical. Returns (canon, fuzzy_used)."""
    n = _norm_key(name)
    if not n:
        return None, False
    if any(_word_match(p, n) for p in _EXCLUDED_NAME_PATTERNS):
        return None, False
    if n in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[n], False
    match = difflib.get_close_matches(n, list(_ALIAS_LOOKUP), n=1, cutoff=0.82)
    if match:
        alias = match[0]
        # Don't let "Hemoglobin" fuzzy-match "Hemoglobin A1c": an input that is a
        # whole-word subset of a longer alias is too ambiguous to trust.
        if not (len(n) < len(alias) and _word_match(n, alias)):
            return _ALIAS_LOOKUP[alias], True
    # last resort: whole-word hit (e.g. "LDL-C (calculated)" -> "ldl c")
    for alias, canon in _ALIAS_LOOKUP.items():
        if _word_match(alias, n):
            return canon, True
    return None, False


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _parse_value(v: Any) -> tuple[float | None, str]:
    """Extract (number, unit-string) from OCR values like '200 mg/dL', 5.7, {'value':..}."""
    unit = ""
    if isinstance(v, dict):
        unit = str(v.get("unit", "") or "")
        v = v.get("value", v.get("result", v.get("val")))
    if isinstance(v, (int, float)):
        return (float(v) if not (isinstance(v, float) and math.isnan(v)) else None, unit)
    s = str(v).strip()
    if "/" in s and len(_NUM_RE.findall(s)) >= 2:  # leave "120/80" to BP parser
        return None, s
    m = _NUM_RE.search(s.replace(",", ""))
    if not m:
        return None, s
    return float(m.group()), (unit + " " + s).lower()


def _to_mg_dl(x: float, unit_blob: str, kind: str) -> float:
    u = unit_blob.lower()
    if "mmol" in u:
        return x * (38.67 if kind == "chol" else 18.015)
    return x


def _detect_unit(unit_blob: str) -> str:
    """Recognise an explicit unit string. Empty string means 'not stated'.

    Allows the unit to be glued to the number ("175cm", "160kg", "5.2mmol/L")
    while still refusing to see an "m" inside "mmol" or an "in" inside "min".
    """
    u = unit_blob.lower()

    def has(pattern: str) -> bool:
        return re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", u) is not None

    if has(r"lbs?|pounds?"):
        return "lb"
    if has(r"kgs?|kilograms?"):
        return "kg"
    if has(r"cm|centimet(?:er|re)s?"):
        return "cm"
    if has(r"mm|millimet(?:er|re)s?"):
        return "mm"
    if has(r"in|inch(?:es)?"):
        return "in"
    if has(r"ft|feet|foot"):
        return "ft"
    if has(r"m|meters?|metres?"):
        return "m"
    return ""


_FEET_IN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:'|’|ft|feet|foot)\s*(?:(\d+(?:\.\d+)?)\s*(?:\"|”|in|inch|inches)?)?",
    re.IGNORECASE,
)


def _parse_height(raw_val: Any, name_hint: str = "") -> tuple[float | None, str, str]:
    """Parse a height into metres using the stated unit. Returns (metres, unit, note)."""
    if isinstance(raw_val, dict):
        v = raw_val.get("value", raw_val.get("result", raw_val.get("val")))
        unit_blob = str(raw_val.get("unit", "") or "")
        s = f"{v} {unit_blob}".strip()
    else:
        s = str(raw_val).strip()
    low = s.lower()

    if re.search(r"'|’", low) or re.search(r"\b(ft|feet|foot)\b", low):
        m = _FEET_IN_RE.search(low)
        if m:
            feet = float(m.group(1))
            inches = float(m.group(2) or 0)
            return (feet * 12 + inches) * 0.0254, "ft/in", f"{feet:g} ft {inches:g} in"

    num, ublob = _parse_value(raw_val)
    if num is None:
        return None, "", ""
    unit = _detect_unit(ublob) or _detect_unit(name_hint)
    if unit == "cm":
        return num / 100.0, "cm", f"{num:g} cm"
    if unit == "mm":
        return num / 1000.0, "mm", f"{num:g} mm"
    if unit == "in":
        return num * 0.0254, "in", f"{num:g} in"
    if unit == "m":
        return num, "m", f"{num:g} m"
    if unit == "ft":
        return num * 0.3048, "ft", f"{num:g} ft"
    # No stated unit: only accept unambiguously cm (100-250) or m (1.0-2.5);
    # values like 67 are ambiguous between inches and cm and must not be guessed.
    if 100 <= num <= 250:
        return num / 100.0, "assumed-cm", f"{num:g} (assumed cm)"
    if 1.0 <= num <= 2.5:
        return num, "assumed-m", f"{num:g} (assumed m)"
    return None, "missing-unit", f"{num:g}"


def _parse_weight(raw_val: Any, name_hint: str = "") -> tuple[float | None, str, str]:
    """Parse a weight into kilograms using the stated unit.

    Returns (kg, unit, note). If no unit (kg/lb) is stated, returns (None, "missing-unit", note)
    rather than guessing, because values like 140 are ambiguous between 140 lb and 140 kg.
    """
    num, ublob = _parse_value(raw_val)
    if num is None:
        return None, "", ""
    unit = _detect_unit(ublob) or _detect_unit(name_hint)
    if unit == "lb":
        return num / 2.20462, "lb", f"{num:g} lb"
    if unit == "kg":
        return num, "kg", f"{num:g} kg"
    return None, "missing-unit", f"{num:g}"


_TRUE_VALUES = {"1", "yes", "y", "true", "t", "current", "current smoker", "former",
                "former smoker", "ever", "history", "positive"}
_FALSE_VALUES = {"0", "no", "n", "false", "f", "never", "non smoker", "nonsmoker",
                 "none", "negative", "no history"}


def _parse_binary(v: Any, canonical: str) -> tuple[float | None, str]:
    """Parse a CDC binary field. Returns (0/1 or None, note). Never returns 2.0."""
    s = _norm_key(str(v))
    if s in _TRUE_VALUES:
        return 1.0, "yes"
    if s in _FALSE_VALUES:
        return 0.0, "no"
    if canonical == "smoker" and re.search(r"\b(pack|packs|cigarette|cigarettes|cigar|cigars|smoke|smoking)\b", s):
        nums = _NUM_RE.findall(s)
        if nums and float(nums[0]) > 0:
            return 1.0, f"derived from '{v}'"
    try:
        f = float(s)
    except (ValueError, TypeError):
        return None, ""
    if f in (0.0, 1.0):
        return f, "yes" if f == 1.0 else "no"
    return None, ""


def _parse_bp_value(v: Any) -> tuple[float | None, float | None]:
    if isinstance(v, dict):
        v = v.get("value", v.get("result", v))
    s = str(v)
    nums = _NUM_RE.findall(s.replace(",", ""))
    if "/" in s and len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return None, None
    return None, None


def _parse_sex(v: Any) -> float | None:
    s = _norm_key(str(v) if not isinstance(v, dict) else str(v.get("value", "")))
    if s in {"1", "male", "m", "man", "boy", "masculino"}:
        return 1.0
    if s in {"0", "female", "f", "woman", "girl", "fem"}:
        return 0.0
    try:
        f = float(str(v))
        return 1.0 if f == 1 else (0.0 if f == 0 else None)
    except (ValueError, TypeError):
        return None


def _age_years_to_band(years: float) -> float:
    bounds = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    for i, b in enumerate(bounds):
        if years < (bounds[i + 1] if i + 1 < len(bounds) else float("inf")):
            if years < 18:
                return 1.0
            return float(i + 1)
    return 13.0


def _iter_records(lab_json: Any) -> list[tuple[str, Any]]:
    """Flatten the three OCR shapes into [(raw_name, raw_value)]."""
    if isinstance(lab_json, dict):
        return list(lab_json.items())
    if isinstance(lab_json, list):
        out = []
        for r in lab_json:
            if isinstance(r, dict):
                name = r.get("test", r.get("test_name", r.get("name", r.get("analyte", ""))))
                out.append((str(name), r))
            else:
                out.append(("", r))
        return out
    raise ValueError("lab_json must be a dict or a list of {test, value, unit} records")


def normalize_labs(lab_json: Any) -> dict:
    """OCR JSON -> canonical labs (weight in kg, height in m) + provenance.

    Never raises on unknown names. Values that cannot be mapped or are invalid
    for a binary field are reported as unknown instead of being guessed.
    """
    canon: dict[str, float | str] = {}
    units: dict[str, str] = {}
    prov: dict[str, str] = {}
    unknown: list[str] = []
    fuzzy_used: list[str] = []
    issues: list[str] = []

    for raw_name, raw_val in _iter_records(lab_json):
        c, fuzzy = _canonical(raw_name or "")
        if c is None:
            # maybe the VALUE holds "120/80"
            s, d = _parse_bp_value(raw_val)
            if s is not None:
                canon["systolic"], canon["diastolic"] = s, d
                prov["systolic"] = prov["diastolic"] = f"parsed '{raw_val}' as BP"
                continue
            unknown.append(str(raw_name))
            continue
        if fuzzy:
            fuzzy_used.append(str(raw_name))

        if c == "bp":
            s, d = _parse_bp_value(raw_val)
            if s is not None:
                canon["systolic"], canon["diastolic"] = s, d
                prov["systolic"] = prov["diastolic"] = f"from '{raw_name}'"
            continue
        if c == "sex":
            val = raw_val.get("value", raw_val) if isinstance(raw_val, dict) else raw_val
            parsed = _parse_sex(val)
            if parsed is not None:
                canon[c] = parsed
                prov[c] = f"from '{raw_name}'"
            else:
                issues.append(f"Sex value '{val}' could not be interpreted; ignored.")
            continue
        if c == "height":
            meters, unit, note = _parse_height(raw_val, str(raw_name))
            if meters is None:
                if unit == "missing-unit":
                    issues.append(
                        f"Height '{note}' has no stated unit (cm, m, or in); ignored to avoid unit misconversion."
                    )
                else:
                    unknown.append(str(raw_name))
                continue
            canon[c] = meters
            units[c] = unit
            prov[c] = f"from '{raw_name}' ({note} -> {meters:.2f} m)" + (" (fuzzy)" if fuzzy else "")
            if unit.startswith("assumed"):
                issues.append(f"Height unit was not stated; {note}. Please confirm the unit.")
            continue
        if c == "weight":
            kg, unit, note = _parse_weight(raw_val, str(raw_name))
            if kg is None:
                if unit == "missing-unit":
                    issues.append(
                        f"Weight '{note}' has no stated unit (kg or lb); ignored to avoid unit misconversion."
                    )
                else:
                    unknown.append(str(raw_name))
                continue
            canon[c] = kg
            units[c] = unit
            prov[c] = f"from '{raw_name}' ({note} -> {kg:.1f} kg)" + (" (fuzzy)" if fuzzy else "")
            continue
        if c in {"smoker", "stroke", "heart"}:
            val = raw_val.get("value", raw_val) if isinstance(raw_val, dict) else raw_val
            parsed, note = _parse_binary(val, c)
            if parsed is None:
                issues.append(f"{c} value '{val}' is not a valid yes/no or 0/1 value; ignored.")
                unknown.append(str(raw_name))
                continue
            canon[c] = parsed
            prov[c] = f"from '{raw_name}' ({note})" + (" (fuzzy)" if fuzzy else "")
            continue

        num, ublob = _parse_value(raw_val)
        if num is None:
            unknown.append(str(raw_name))
            continue

        note = ""
        if c in {"total_chol", "hdl", "ldl", "triglycerides"}:
            converted = _to_mg_dl(num, ublob, "chol")
            if converted != num:
                note = f"converted {num:g} mmol/L -> {converted:.0f} mg/dL"
            num = converted
        elif c in {"glucose", "glucose_fasting", "glucose_random"}:
            converted = _to_mg_dl(num, ublob, "gluc")
            if converted != num:
                note = f"converted {num:g} mmol/L -> {converted:.0f} mg/dL"
            num = converted
        elif c == "hba1c":
            u_lower = ublob.lower()
            is_pct = "%" in u_lower or "pct" in u_lower or "percent" in u_lower
            if "mmol" in u_lower or (num > 20.0 and not is_pct):
                ngsp = round(ifcc_to_ngsp(num), 1)
                canon[c] = ngsp
                units[c] = "%"
                prov[c] = (
                    f"from '{raw_name}' (converted {num:g} mmol/mol IFCC -> {ngsp}% NGSP)"
                    + (" (fuzzy)" if fuzzy else "")
                )
                continue

        canon[c] = num
        units[c] = ublob
        prov[c] = f"from '{raw_name}'" + (f" ({note})" if note else "") + (" (fuzzy)" if fuzzy else "")

    return {
        "canonical": canon,
        "units": units,
        "provenance": prov,
        "unknown_fields": unknown,
        "fuzzy_matched": fuzzy_used,
        "issues": issues,
    }


def labs_to_cdc(lab_json: Any) -> dict:
    """Full adapter: OCR JSON -> {cdc_partial, lab_signals, provenance, warnings}."""
    norm = normalize_labs(lab_json)
    c, prov = norm["canonical"], norm["provenance"]
    cdc: dict[str, float] = {f: float("nan") for f in CDC_FEATURES}
    warnings: list[str] = list(norm.get("issues", []))

    if "systolic" in c or "diastolic" in c:
        s, d = c.get("systolic"), c.get("diastolic")
        if s is not None and not is_plausible("systolic", float(s)):
            warnings.append(
                f"Systolic blood pressure {float(s):g} mmHg is outside physiological bounds "
                f"[{BOUNDS['systolic'][0]:g}-{BOUNDS['systolic'][1]:g}]; ignored."
            )
            s = None
        if d is not None and not is_plausible("diastolic", float(d)):
            warnings.append(
                f"Diastolic blood pressure {float(d):g} mmHg is outside physiological bounds "
                f"[{BOUNDS['diastolic'][0]:g}-{BOUNDS['diastolic'][1]:g}]; ignored."
            )
            d = None
        if s is not None or d is not None:
            flag = ((s is not None and float(s) >= SYS_CUTOFF) or (d is not None and float(d) >= DIA_CUTOFF))
            cdc["HighBP"] = 1.0 if flag else 0.0
            prov["HighBP"] = f"single-reading proxy: AHA rule sys>=130 or dia>=80 (sys={s}, dia={d})"
            warnings.append(
                "HighBP was approximated from a single blood pressure reading (AHA sys>=130 or dia>=80); "
                "the BRFSS training feature represents 'ever told by a doctor' and may differ from a single measurement."
            )

    if "total_chol" in c or "ldl" in c:
        chol_flag: float | None = None
        if "total_chol" in c:
            tc = float(c["total_chol"])
            if is_plausible("total_chol", tc):
                chol_flag = 1.0 if tc >= TOTAL_CHOL_CUTOFF else 0.0
                prov["HighChol"] = f"total {tc:.0f} mg/dL vs 200"
            else:
                warnings.append(
                    f"Total cholesterol {tc:g} mg/dL is outside physiological bounds "
                    f"[{BOUNDS['total_chol'][0]:g}-{BOUNDS['total_chol'][1]:g}]; ignored."
                )
        if chol_flag is None and "ldl" in c:
            ldl = float(c["ldl"])
            if is_plausible("ldl", ldl):
                chol_flag = 1.0 if ldl >= LDL_FALLBACK_CUTOFF else 0.0
                prov["HighChol"] = f"LDL fallback {ldl:.0f} mg/dL vs 130"
            else:
                warnings.append(
                    f"LDL {ldl:g} mg/dL is outside physiological bounds "
                    f"[{BOUNDS['ldl'][0]:g}-{BOUNDS['ldl'][1]:g}]; ignored."
                )
        if chol_flag is not None:
            cdc["HighChol"] = chol_flag
            cdc["CholCheck"] = 1.0
            prov["CholCheck"] = "cholesterol panel present in labs"
            if "HighChol" in prov:
                prov["HighChol"] = f"single-reading proxy: {prov['HighChol']}"
            warnings.append(
                "HighChol was approximated from a single lipid measurement; "
                "the BRFSS training feature represents 'ever told by a doctor' and may not reflect prior diagnosis or lipid-lowering treatment."
            )

    if "bmi" in c:
        bmi = float(c["bmi"])
        if is_plausible("bmi", bmi):
            cdc["BMI"] = bmi
            prov["BMI"] = prov.get("bmi", "direct BMI")
        else:
            warnings.append(
                f"BMI {bmi:g} is outside physiological bounds "
                f"[{BOUNDS['bmi'][0]:g}-{BOUNDS['bmi'][1]:g}]; ignored."
            )
    elif "weight" in c and "height" in c:
        w, h = float(c["weight"]), float(c["height"])  # already kg / m
        if not is_plausible("weight_kg", w):
            warnings.append(
                f"Weight {w:g} kg is outside physiological bounds "
                f"[{BOUNDS['weight_kg'][0]:g}-{BOUNDS['weight_kg'][1]:g}]; BMI not computed."
            )
        elif not is_plausible("height_m", h):
            warnings.append(
                f"Height {h:g} m is outside physiological bounds "
                f"[{BOUNDS['height_m'][0]:g}-{BOUNDS['height_m'][1]:g}]; BMI not computed."
            )
        else:
            bmi = w / (h * h)
            if is_plausible("bmi", bmi):
                cdc["BMI"] = bmi
                prov["BMI"] = f"computed {w:.1f} kg / {h:.2f} m^2 = {bmi:.1f}"
            else:
                warnings.append(
                    f"Computed BMI {bmi:.1f} is outside physiological bounds "
                    f"[{BOUNDS['bmi'][0]:g}-{BOUNDS['bmi'][1]:g}]; ignored."
                )
    elif "weight" in c or "height" in c:
        warnings.append("Only one of weight/height present; BMI left missing.")

    for direct, cdc_name in [("smoker", "Smoker"), ("stroke", "Stroke"),
                             ("heart", "HeartDiseaseorAttack"), ("age", "Age"),
                             ("sex", "Sex")]:
        if direct not in c:
            continue
        if direct == "age":
            years = float(c["age"])
            if not is_plausible("age_years", years):
                warnings.append(
                    f"Age {years:g} years is outside physiological bounds "
                    f"[{BOUNDS['age_years'][0]:g}-{BOUNDS['age_years'][1]:g}]; ignored."
                )
                continue
            cdc["Age"] = _age_years_to_band(years)
            prov["Age"] = f"{years:g}y -> band {cdc['Age']:.0f}"
        else:
            cdc[cdc_name] = float(c[direct])
            prov[cdc_name] = prov.get(direct, "")

    # direct CDC passthrough (e.g. app survey already collected them).
    # Never clobber a value already derived from canonical labs (e.g. Age years->band).
    for raw_name, raw_val in _iter_records(lab_json):
        target = next((f for f in CDC_FEATURES if _norm_key(f) == _norm_key(raw_name)), None)
        if target is None or target in prov:
            continue
        v = raw_val.get("value", raw_val) if isinstance(raw_val, dict) else raw_val
        try:
            fv = float(v)
        except (ValueError, TypeError):
            warnings.append(f"{target} value '{v}' is not numeric; ignored.")
            continue
        if target in BINARY_CDC:
            if fv not in (0.0, 1.0):
                warnings.append(f"{target}={fv:g} is not a valid 0/1 value; ignored.")
                continue
            cdc[target] = fv
        elif target == "BMI":
            if not is_plausible("bmi", fv):
                warnings.append(
                    f"BMI {fv:g} is outside physiological bounds "
                    f"[{BOUNDS['bmi'][0]:g}-{BOUNDS['bmi'][1]:g}]; ignored."
                )
                continue
            cdc[target] = fv
        elif target == "Age":
            if not is_plausible("age_years", fv):
                warnings.append(
                    f"Age {fv:g} years is outside physiological bounds; ignored."
                )
                continue
            if fv > 13:  # raw years, not a band
                cdc["Age"] = _age_years_to_band(fv)
                prov["Age"] = f"{fv:g}y -> band {cdc['Age']:.0f} (passthrough)"
                continue
            cdc[target] = fv
        else:
            cdc[target] = fv
        prov[target] = "direct CDC value"

    signals = {k: c[k] for k in ("glucose_fasting", "glucose_random", "glucose", "hba1c") if k in c}
    if signals:
        warnings.append(
            "Glucose/HbA1c extracted but NOT model inputs (CDC-21 has no glucose slot); "
            "evaluated via clinical ADA rules and shown in lab_signals/clinical_assessment.")

    clinical_assessment = evaluate_glycemic_signals(signals)
    if clinical_assessment and clinical_assessment.get("warnings"):
        warnings.extend(clinical_assessment["warnings"])

    filled = {k: v for k, v in cdc.items() if not math.isnan(v)}
    missing = [k for k, v in cdc.items() if math.isnan(v)]
    return {
        "cdc_partial": cdc,
        "filled": filled,
        "missing": missing,
        "lab_signals": signals,
        "clinical_assessment": clinical_assessment,
        "glycemic_alert": clinical_assessment,  # backward compatibility alias
        "provenance": prov,
        "unknown_fields": norm["unknown_fields"],
        "fuzzy_matched": norm["fuzzy_matched"],
        "warnings": warnings,
    }


def vectorize(cdc_partial: dict) -> list:
    """Ordered 21-vector (NaN where missing) ready for a NaN-tolerant model."""
    return [float(cdc_partial.get(f, float("nan"))) for f in CDC_FEATURES]
