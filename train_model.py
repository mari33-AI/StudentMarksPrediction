"""
train_model.py
----------------
Trains a Machine Learning model (Random Forest Regressor) that predicts a
student's expected FINAL exam percentage from:
    - Marks in 5 subjects (internal / assignment marks, 0-100 each)
    - Attendance percentage
    - Average daily study hours

Since we don't have a real institutional dataset, this script generates a
realistic SYNTHETIC dataset where the final percentage depends on the inputs
through non-linear, noisy relationships (so the model genuinely has to learn
a mapping rather than just averaging numbers). The trained model is saved to
model/student_model.pkl using joblib so app.py can load it at runtime.

Run once:  python3 train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_SAMPLES = 4000

SUBJECTS = ["maths", "science", "english", "computer_science", "social_studies"]


def generate_synthetic_dataset(n=N_SAMPLES):
    data = {}

    # Subject internal marks - correlated with a hidden "ability" factor
    ability = np.random.normal(65, 15, n).clip(5, 100)

    for subject in SUBJECTS:
        subject_noise = np.random.normal(0, 8, n)
        subject_bias = np.random.uniform(-4, 4)  # some subjects run slightly harder/easier
        marks = ability + subject_noise + subject_bias
        data[subject] = marks.clip(0, 100)

    attendance = np.random.normal(78, 14, n).clip(30, 100)
    study_hours = np.random.normal(3.2, 1.6, n).clip(0, 10)

    data["attendance"] = attendance
    data["study_hours"] = study_hours

    df = pd.DataFrame(data)

    subject_avg = df[SUBJECTS].mean(axis=1)

    # Attendance and study hours give a diminishing-returns style boost
    attendance_effect = (df["attendance"] - 75) * 0.12
    study_effect = np.log1p(df["study_hours"]) * 4.5

    noise = np.random.normal(0, 4.5, n)  # exam-day unpredictability

    final_percentage = (
        subject_avg * 0.78
        + attendance_effect
        + study_effect
        + noise
    ).clip(0, 100)

    df["final_percentage"] = final_percentage
    return df


def band_grade(pct):
    if pct >= 90:
        return "A+"
    elif pct >= 80:
        return "A"
    elif pct >= 70:
        return "B+"
    elif pct >= 60:
        return "B"
    elif pct >= 50:
        return "C"
    elif pct >= 40:
        return "D"
    else:
        return "F"


def main():
    print("Generating synthetic training data...")
    df = generate_synthetic_dataset()

    feature_cols = SUBJECTS + ["attendance", "study_hours"]
    X = df[feature_cols]
    y = df["final_percentage"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=4,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Validation MAE: {mae:.2f} marks")
    print(f"Validation R^2: {r2:.3f}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_cols": feature_cols,
            "subjects": SUBJECTS,
            "metrics": {"mae": mae, "r2": r2},
        },
        "model/student_model.pkl",
    )
    print("Saved model to model/student_model.pkl")


if __name__ == "__main__":
    main()
