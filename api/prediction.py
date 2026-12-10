
import joblib
import pandas as pd
from pathlib import Path


# =====================================================
# STEP 1: MODEL PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "ml_model"
    / "saved_models"
    / "credit_score_model.pkl"
)


# =====================================================
# STEP 2: LOAD TRAINED MODEL
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Credit Score Model Loaded Successfully!")


# =====================================================
# STEP 3: LOAN TYPE FEATURE ENGINEERING
# =====================================================

def calculate_loan_type_count(value):

    if pd.isna(value):
        return 0.0

    value = str(value).strip()

    if value.lower() in ["", "_", "not specified"]:
        return 0.0

    loan_types = [
        item.strip().lower()
        for item in value.split(",")
    ]

    loan_types = [
        item for item in loan_types
        if item not in [
            "",
            "_",
            "not specified",
            "and"
        ]
    ]

    return float(len(loan_types))


# =====================================================
# STEP 4: PREDICTION FUNCTION
# =====================================================

def predict_credit_score(customer_data):

    # Convert input into DataFrame
    data = pd.DataFrame([customer_data])

    # Feature Engineering
    if "Type_of_Loan" not in data.columns:
        data["Type_of_Loan"] = pd.NA

    data["Loan_Type_Count"] = (
        data["Type_of_Loan"]
        .apply(calculate_loan_type_count)
    )

    # Remove original loan column
    data = data.drop(
        columns=["Type_of_Loan"]
    )

    # Match training features
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model feature information is missing. "
            "Please retrain the model."
        )

    expected_features = list(
        model.feature_names_in_
    )

    for column in expected_features:

        if column not in data.columns:
            data[column] = None

    # Maintain original feature order
    data = data[expected_features]

    # Make prediction
    prediction = model.predict(data)

    predicted_score = str(prediction[0])

    print("\n========== PREDICTION RESULT ==========")
    print("Predicted Credit Score:", predicted_score)

    # Prediction probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(data)[0]

        print("\nPrediction Probabilities:")

        for label, probability in zip(
            model.classes_,
            probabilities
        ):
            print(
                f"{label}: {probability:.4f}"
            )

    print("=======================================")

    return predicted_score