"""
train_model.py
Trains a model that predicts a likely health risk category from Glucose,
Haemoglobin, and Cholesterol values.

Thresholds used are based on commonly cited general reference ranges:
  Glucose (fasting, mg/dL):      Normal < 100 | Prediabetes 100-125 | Diabetes >= 126
  Haemoglobin (g/dL):            Low < 12 (female) / < 13 (male) -- we use a simplified 12 cutoff
  Cholesterol (Total, mg/dL):    Desirable < 200 | Borderline 200-239 | High >= 240

Uses a Random Forest instead of Logistic Regression: the labeling rule below has
sharp threshold cutoffs (e.g. glucose >= 126), and tree-based models capture
hard thresholds far more accurately than a linear model, which can only draw
smooth/linear decision boundaries.

This is a simplified educational model, not a medical diagnostic tool.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

np.random.seed(42)

def label_row(glucose, hba, chol):
    score = 0
    if glucose >= 126:
        score += 2
    elif glucose >= 100:
        score += 1
    if hba < 12:
        score += 1
    if chol >= 240:
        score += 2
    elif chol >= 200:
        score += 1

    if score >= 3:
        return "High Risk"
    elif score >= 1:
        return "Moderate Risk"
    else:
        return "Low Risk"

# Generate synthetic but realistic training data (more samples = better fit)
n = 20000
glucose = np.random.normal(105, 35, n).clip(60, 320)
hba = np.random.normal(13.5, 2.5, n).clip(6, 19)
chol = np.random.normal(190, 50, n).clip(100, 350)

labels = [label_row(g, h, c) for g, h, c in zip(glucose, hba, chol)]

df = pd.DataFrame({"Glucose": glucose, "Haemoglobin": hba, "Cholesterol": chol, "Risk": labels})

X = df[["Glucose", "Haemoglobin", "Cholesterol"]].to_numpy()
y = df["Risk"].to_numpy()

# Hold out a test set so accuracy reflects unseen data, not just memorization
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42
)
model.fit(X_train_scaled, y_train)

train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)
print(f"Training accuracy: {train_acc:.3f}")
print(f"Test accuracy:     {test_acc:.3f}")
print(df["Risk"].value_counts())

# Refit on the FULL dataset before saving, so the deployed model uses all available data
X_full_scaled = scaler.fit_transform(X)
model.fit(X_full_scaled, y)

joblib.dump(model, "risk_model.joblib")
joblib.dump(scaler, "risk_scaler.joblib")
print("Saved risk_model.joblib and risk_scaler.joblib")
