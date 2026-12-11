
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "ml_model"
    / "saved_models"
    / "credit_score_model.pkl"
)

# Model will load only when prediction is requested
model = None


def get_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        model = joblib.load(MODEL_PATH)
        print("Credit Score Model Loaded Successfully!")

    return model


def calculate_loan_type_count(value):

    if pd.isna(value):
        return 0.0

    value = str(value).strip()

    if value.lower() in ["", "_", "not specified"]:
        return 0.0

    loan_types = [
        item.strip().lower()
        for item in value.split(",")
        if item.strip().lower() not in [
            "", "_", "not specified", "and"
        ]
    ]

    return float(len(loan_types))


def predict_credit_score(customer_data):

    model = get_model()

    data = pd.DataFrame([customer_data])

    if "Type_of_Loan" not in data.columns:
        data["Type_of_Loan"] = pd.NA

    data["Loan_Type_Count"] = (
        data["Type_of_Loan"]
        .apply(calculate_loan_type_count)
    )

    data = data.drop(columns=["Type_of_Loan"])

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model feature information is missing."
        )

    expected_features = list(model.feature_names_in_)

    for column in expected_features:
        if column not in data.columns:
            data[column] = None

    data = data[expected_features]

    prediction = model.predict(data)

    return str(prediction[0])

