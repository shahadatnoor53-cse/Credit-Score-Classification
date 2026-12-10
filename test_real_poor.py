
import pandas as pd
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned" / "train_clean.csv"

MODEL_PATH = (
    BASE_DIR / "ml_model" /
    "saved_models" / "credit_score_model.pkl"
)

# Load dataset and trained model
df = pd.read_csv(DATA_PATH, low_memory=False)
model = joblib.load(MODEL_PATH)

# Select one actual Poor customer
poor = df[df["Credit_Score"] == "Poor"]

sample = poor.iloc[[0]].copy()

# Same feature engineering as training
loan_data = sample["Type_of_Loan"].astype("string")

loan_data = loan_data.replace(
    ["Not Specified", "_", ""],
    pd.NA
)

sample["Loan_Type_Count"] = (
    loan_data.str.count(",") + 1
).astype("float64")

# Prepare input features
drop_columns = [
    "Credit_Score",
    "ID",
    "Customer_ID",
    "Name",
    "SSN",
    "Type_of_Loan"
]

X_test = sample.drop(
    columns=drop_columns,
    errors="ignore"
)

# Match model training features
expected_features = list(model.feature_names_in_)

for column in expected_features:
    if column not in X_test.columns:
        X_test[column] = None

X_test = X_test[expected_features]

# Predict using the complete trained pipeline
prediction = model.predict(X_test)[0]

print("\n========== REAL POOR CUSTOMER TEST ==========")
print("Actual Credit Score: Poor")
print("Predicted Credit Score:", prediction)

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X_test)[0]

    print("\nPrediction Probabilities:")

    for label, probability in zip(
        model.classes_, probabilities
    ):
        print(f"{label}: {probability:.4f}")

print("==============================================")
