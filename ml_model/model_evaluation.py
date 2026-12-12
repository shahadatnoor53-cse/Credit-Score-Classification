
# =====================================================
# CREDIT SCORE CLASSIFICATION
# MODEL EVALUATION
# =====================================================
import gc
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =====================================================
# STEP 1: PROJECT PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "cleaned" / "train_clean.csv"
)

MODEL_PATH = (
    BASE_DIR / "ml_model" / "saved_models"
    / "credit_score_model.pkl"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n======================================")
print(" CREDIT SCORE MODEL EVALUATION")
print("======================================")


# =====================================================
# STEP 2: LOAD DATASET
# =====================================================

print("\n[STEP 1] Loading Dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

df = df.dropna(
    subset=["Credit_Score", "Customer_ID"]
).copy()

df["Credit_Score"] = (
    df["Credit_Score"].astype(str).str.strip()
)

df = df[
    df["Credit_Score"].isin(
        ["Good", "Standard", "Poor"]
    )
].copy()

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# =====================================================
# STEP 3: FEATURE ENGINEERING
# =====================================================

print("\n[STEP 2] Preparing Features...")

if "Type_of_Loan" in df.columns:

    loan_data = df["Type_of_Loan"].astype("string")

    loan_data = loan_data.replace(
        ["Not Specified", "_", ""],
        pd.NA
    )

    df["Loan_Type_Count"] = (
        loan_data.str.count(",") + 1
    ).astype("float64")


# =====================================================
# STEP 4: SEPARATE FEATURES AND TARGET
# =====================================================

y = df["Credit_Score"]

groups = df["Customer_ID"].copy()

drop_columns = [
    "Credit_Score",
    "ID",
    "Customer_ID",
    "Name",
    "SSN",
    "Type_of_Loan"
]

X = df.drop(
    columns=drop_columns,
    errors="ignore"
)

X = X.dropna(axis=1, how="all")


# =====================================================
# STEP 5: RECREATE VALIDATION SPLIT
# =====================================================

print("\n[STEP 3] Creating Validation Dataset...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, val_index = next(
    splitter.split(X, y, groups)
)

X_val = X.iloc[val_index]

y_val = y.iloc[val_index]

print("Validation Records:", len(X_val))


# =====================================================
# STEP 6: LOAD TRAINED MODEL
# =====================================================

print("\n[STEP 4] Loading Trained Model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully!")


# =====================================================
# STEP 7: MAKE PREDICTIONS
# =====================================================

print("\n[STEP 5] Making Predictions...")

predictions = model.predict(X_val)

print("Prediction Completed!")


# =====================================================
# STEP 8: MODEL PERFORMANCE
# =====================================================

print("\n[STEP 6] Evaluating Model...")

accuracy = accuracy_score(
    y_val, predictions
)

precision = precision_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))

print("Precision:", round(precision, 4))

print("Recall:", round(recall, 4))

print("Macro F1 Score:", round(f1, 4))


# =====================================================
# STEP 9: CLASSIFICATION REPORT
# =====================================================

print("\n[STEP 7] Classification Report...")

report = classification_report(
    y_val,
    predictions,
    labels=["Good", "Standard", "Poor"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print(report_df)

report_df.to_csv(
    OUTPUT_DIR / "classification_report.csv"
)


# =====================================================
# STEP 10: CONFUSION MATRIX
# =====================================================

print("\n[STEP 8] Creating Confusion Matrix...")

class_labels = ["Good", "Standard", "Poor"]

cm = confusion_matrix(
    y_val,
    predictions,
    labels=class_labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Random Forest - Confusion Matrix")

plt.xlabel("Predicted Credit Score")

plt.ylabel("Actual Credit Score")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()


# =====================================================
# STEP 11: FEATURE IMPORTANCE
# =====================================================

print("\n[STEP 9] Calculating Feature Importance...")

classifier = model.named_steps["classifier"]

preprocessor = model.named_steps["preprocessing"]

if not hasattr(classifier, "feature_importances_"):

    raise ValueError(
        "Selected model does not support Feature Importance."
    )

feature_names = preprocessor.get_feature_names_out()

importance_values = classifier.feature_importances_

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importance_values

})

importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("numeric__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Important Features:")

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)


# =====================================================
# STEP 12: FEATURE IMPORTANCE VISUALIZATION
# =====================================================

top_features = importance_df.head(20)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Top 20 Feature Importance")

plt.xlabel("Importance Score")

plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.show()


# =====================================================
# STEP 13: SAVE EVALUATION RESULTS
# =====================================================

metrics_df = pd.DataFrame([{

    "Model": "Random Forest",

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "Macro_F1": f1

}])

metrics_df.to_csv(
    OUTPUT_DIR / "evaluation_metrics.csv",
    index=False
)


# =====================================================
# STEP 14: FINAL RESULT
# =====================================================

print("\n======================================")

print(" MODEL EVALUATION COMPLETED!")

print("======================================")

print("Accuracy:", round(accuracy, 4))

print("Macro F1:", round(f1, 4))

print("Output Directory:", OUTPUT_DIR)

print("\nAll Evaluation Files Saved Successfully!")

print("======================================")
