import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from preprocess import load_clean_data

# 1. Load cleaned data
X, y = load_clean_data()

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Train CatBoost
print("\nTraining CatBoost...")
model = CatBoostClassifier(
    iterations=300, learning_rate=0.05, depth=6,
    random_seed=42, verbose=False
)
model.fit(X_train, y_train)

# 4. Reference distribution (held-out test scores)
ref_scores = np.sort(model.predict_proba(X_test)[:, 1])

LOW_PCT = 50    # below 50th percentile -> Lower
HIGH_PCT = 80   # above 80th percentile -> Higher

# 5. predict_risk
def predict_risk(patient_data):
    """
    Returns a RELATIVE score: where this person ranks compared to the
    cardio dataset test records. NOT a real probability of disease
    (the dataset is ~50/50, far above real-world prevalence).
    """
    if isinstance(patient_data, dict):
        patient_df = pd.DataFrame([patient_data])
    else:
        patient_df = patient_data.copy()

    patient_df = patient_df[X.columns]

    score = model.predict_proba(patient_df)[:, 1][0]
    percentile = np.searchsorted(ref_scores, score, side="right") / len(ref_scores) * 100

    if percentile < LOW_PCT:
        category = "Lower relative to dataset"
    elif percentile < HIGH_PCT:
        category = "Medium relative to dataset"
    else:
        category = "Higher relative to dataset"

    return {
        "Relative Score (percentile)": round(float(percentile), 1),
        "Category": category,
        "Note": "Screening estimate for awareness only. Not a probability and not a medical diagnosis."
    }

# 6. Tests
print("\n" + "=" * 50)
high_patient = {
    "age": 62.0, "gender": 1, "height": 168, "weight": 95.0,
    "ap_hi": 160, "ap_lo": 100, "cholesterol": 3, "gluc": 3,
    "smoke": 1, "alco": 0, "active": 0
}
low_patient = {
    "age": 35.0, "gender": 2, "height": 178, "weight": 68.0,
    "ap_hi": 110, "ap_lo": 70, "cholesterol": 1, "gluc": 1,
    "smoke": 0, "alco": 0, "active": 1
}
print("High risk profile:", predict_risk(high_patient))
print("Low risk profile: ", predict_risk(low_patient))
print("=" * 50)