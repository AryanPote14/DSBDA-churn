"""
train_model.py
--------------
Loads the real ecommerce customer dataset (2000 rows), preprocesses it,
trains a Random Forest Classifier, and saves the trained model as model.pkl.

Dataset schema:
  Customer_ID       int   (dropped)
  Age               int
  Gender            str   Male / Female -> 0 / 1
  Annual_Income     int
  Spending_Score    int   1-100
  Membership_Years  float
  Online_Purchases  int
  Discount_Usage    float 0.0-1.0  (already numeric)
  Churn             int   0 / 1    (target column, already numeric)

Run ONCE before starting the Flask app:
    python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# -- 1. Load dataset ----------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv("ecommerce_customer_data.csv")
print(f"  Shape: {df.shape}")
print(df.head(3).to_string())

# -- 2. Drop non-predictive columns -------------------------------------------
df.drop(columns=["Customer_ID"], inplace=True, errors="ignore")

# -- 3. Handle missing values --------------------------------------------------
for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# -- 4. Encode categorical columns --------------------------------------------
# Gender: Male -> 0, Female -> 1
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# NOTE: Discount_Usage is already a float (0.0-1.0) — no encoding needed
# NOTE: Churn is already 0 / 1 — no encoding needed

print("\nData types after encoding:")
print(df.dtypes)

# -- 5. Features and target ---------------------------------------------------
X = df.drop(columns=["Churn"])
y = df["Churn"]

print(f"\nFeatures: {list(X.columns)}")
print(f"Class distribution:\n{y.value_counts()}")
print(f"Churn rate: {y.mean()*100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")

# -- 6. Train Random Forest ---------------------------------------------------
print("\nTraining Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
model.fit(X_train, y_train)

# -- 7. Evaluate --------------------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f} ({acc*100:.1f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

feat_imp = pd.Series(model.feature_importances_, index=X.columns)
print("\nFeature Importances (sorted):")
print(feat_imp.sort_values(ascending=False).to_string())

# -- 8. Save model ------------------------------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n  model.pkl saved successfully!")
print("   You can now run:  python app.py")
