import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier

# 1. Load Dataset
print("Loading Heart Disease dataset...")
df = pd.read_csv("heart_disease_health_indicators_BRFSS2015.csv")
print("Rows before dropping duplicates:", len(df))
df = df.drop_duplicates()
print("Rows after dropping duplicates: ", len(df))


# 2. Separate Features and Target
X = df.drop("HeartDiseaseorAttack", axis=1)
y = df["HeartDiseaseorAttack"]

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Train the Final Tuned Model (In-Memory, without saving to disk)
print("\nTraining the Final Tuned Model with Best Hyperparameters...")
final_model = CatBoostClassifier(
    learning_rate=0.03,   # Updated from tuning
    l2_leaf_reg=5,        # Updated from tuning
    iterations=500,       # Updated from tuning
    depth=6,              # Updated from tuning
    random_seed=42,
    verbose=False,
    thread_count=-1,
    auto_class_weights="Balanced" 
)
final_model.fit(X_train, y_train)

# 5. Reference distribution (held-out test scores)
ref_scores = np.sort(final_model.predict_proba(X_test)[:, 1])

LOW_PCT = 50    # below 50th percentile -> Lower
HIGH_PCT = 80   # above 80th percentile -> Higher

def predict_risk(patient_data):
    """
    Returns a RELATIVE score: where this patient ranks compared to
    the BRFSS 2015 test respondents. NOT a real probability of disease.
    """
    if isinstance(patient_data, dict):
        patient_df = pd.DataFrame([patient_data])
    else:
        patient_df = patient_data.copy()

    patient_df = patient_df[X.columns] 

    score = final_model.predict_proba(patient_df)[:, 1][0]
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

# 6. Test the Function
print("\n" + "="*50)
print("Testing predict_risk function")
print("="*50)

high_patient = {
    'HighBP': 1.0, 'HighChol': 1.0, 'CholCheck': 1.0, 'BMI': 30.0,
    'Smoker': 1.0, 'Stroke': 0.0, 'Diabetes': 1.0, 'PhysActivity': 0.0,
    'Fruits': 0.0, 'Veggies': 1.0, 'HvyAlcoholConsump': 0.0,
    'AnyHealthcare': 1.0, 'NoDocbcCost': 0.0, 'GenHlth': 4.0,
    'MentHlth': 10.0, 'PhysHlth': 15.0, 'DiffWalk': 1.0,
    'Sex': 1.0, 'Age': 10.0, 'Education': 4.0, 'Income': 5.0
}

low_patient = {
    'HighBP': 0.0, 'HighChol': 0.0, 'CholCheck': 1.0, 'BMI': 22.0,
    'Smoker': 0.0, 'Stroke': 0.0, 'Diabetes': 0.0, 'PhysActivity': 1.0,
    'Fruits': 1.0, 'Veggies': 1.0, 'HvyAlcoholConsump': 0.0,
    'AnyHealthcare': 1.0, 'NoDocbcCost': 0.0, 'GenHlth': 1.0,
    'MentHlth': 0.0, 'PhysHlth': 0.0, 'DiffWalk': 0.0,
    'Sex': 0.0, 'Age': 3.0, 'Education': 6.0, 'Income': 8.0
}

print("High risk profile:", predict_risk(high_patient))
print("Low risk profile: ", predict_risk(low_patient))
print("="*50)