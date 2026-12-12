
# =====================================================
# CREDIT SCORE CLASSIFICATION
# MACHINE LEARNING MODEL TRAINING
# =====================================================
import gc
import pandas as pd
import numpy as np
import joblib
import warnings

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# =====================================================
# STEP 1: PROJECT PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "cleaned" / "train_clean.csv"
)

MODEL_DIR = BASE_DIR / "ml_model" / "saved_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print(" CREDIT SCORE CLASSIFICATION SYSTEM")
print("======================================")


# =====================================================
# STEP 2: LOAD DATASET
# =====================================================

print("\n[STEP 1] Loading Dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# =====================================================
# STEP 3: DATA VALIDATION
# =====================================================

required_columns = ["Credit_Score", "Customer_ID"]

for col in required_columns:

    if col not in df.columns:
        raise ValueError(f"Required column missing: {col}")

df = df.dropna(
    subset=["Credit_Score", "Customer_ID"]
).copy()

df["Credit_Score"] = df["Credit_Score"].astype(str).str.strip()

df = df[
    df["Credit_Score"].isin(
        ["Good", "Standard", "Poor"]
    )
].copy()
print("\nTarget Distribution:")
print(df["Credit_Score"].value_counts())

# =====================================================
# STEP 4: FEATURE ENGINEERING
# =====================================================

print("\n[STEP 2] Feature Engineering...")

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
        if item not in ["", "_", "not specified", "and"]
    ]

    return float(len(loan_types))


if "Type_of_Loan" in df.columns:

    df["Loan_Type_Count"] = (
        df["Type_of_Loan"]
        .apply(calculate_loan_type_count)
    )

print("Feature Engineering Completed!")

# =====================================================
# STEP 5: SEPARATE FEATURES AND TARGET
# =====================================================

y = df["Credit_Score"]

# Customer_ID is used only for grouping.
# It will not be given to the ML model.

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

# Remove any columns containing only missing values
X = X.dropna(axis=1, how="all")

categorical_features = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()
print("\nCredit History Age Samples:")
print(df["Credit_History_Age"].head(10).tolist())

print("\nCredit History Age Statistics:")
print(df["Credit_History_Age"].describe())

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


# =====================================================
# STEP 6: CUSTOMER-WISE DATA SPLITTING
# =====================================================

print("\n[STEP 3] Splitting Dataset...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, val_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index]
X_val = X.iloc[val_index]

y_train = y.iloc[train_index]
y_val = y.iloc[val_index]

train_groups = set(groups.iloc[train_index])
val_groups = set(groups.iloc[val_index])

common_customers = train_groups.intersection(
    val_groups
)

print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))

print("Training Customers:", len(train_groups))
print("Validation Customers:", len(val_groups))

print("Common Customers:", len(common_customers))

if common_customers:
    raise ValueError(
        "Customer leakage detected! Check data splitting."
    )


# =====================================================
# STEP 7: DATA PREPROCESSING
# =====================================================

print("\n[STEP 4] Preparing Preprocessing Pipeline...")


def create_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler(with_mean=False)
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor


print("Preprocessing Pipeline Created!")


# =====================================================
# STEP 8: DEFINE MACHINE LEARNING MODELS
# =====================================================


print("\n[STEP 5] Initializing Models...")

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=10,
        max_leaf_nodes=300,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=10,
        max_leaf_nodes=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    ),

    "Balanced Random Forest": BalancedRandomForestClassifier(
        n_estimators=30,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=10,
        max_leaf_nodes=300,
        sampling_strategy="all",
        replacement=True,
        random_state=42,
        n_jobs=1
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

}

print("Total Models:", len(models))



# =====================================================
# STEP 9: TRAIN AND EVALUATE MODELS
# =====================================================

print("\n[STEP 6] Starting Model Training...")

results = []

best_score = -1

best_model = None

best_model_name = None

for name, classifier in models.items():

    print("\n" + "=" * 55)
    print("TRAINING MODEL:", name)
    print("=" * 55)

    pipeline = Pipeline([

        (
            "preprocessing",
            create_preprocessor()
        ),

        (
            "classifier",
            classifier
        )

    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Prediction
    predictions = pipeline.predict(X_val)

    # Evaluation metrics
    accuracy = accuracy_score(
        y_val,
        predictions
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

    print("\nAccuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("Macro F1 Score:", round(f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_val,
            predictions,
            labels=["Good", "Standard", "Poor"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_val,
            predictions,
            labels=["Good", "Standard", "Poor"]
        )
    )

    # Save evaluation results

    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "Macro_F1": f1

    })

    # Select best model using Macro F1
    if f1 > best_score:

        best_score = f1
        best_model = pipeline
        best_model_name = name

    # Release temporary prediction data
    del predictions

    # Release non-best model pipelines
    if name != best_model_name:
        del pipeline

    import gc
    gc.collect()


   
# =====================================================
# STEP 10: MODEL COMPARISON
# =====================================================

print("\n" + "=" * 55)

print("MODEL PERFORMANCE COMPARISON")

print("=" * 55)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

print(
    results_df.to_string(index=False)
)

# =====================================================
# STEP 11: SAVE BEST MODEL CANDIDATE
# =====================================================


print("\n[STEP 11] Saving Best Model Candidate...")

model_path = (
    MODEL_DIR / "credit_score_model_final_candidate.pkl"
)

joblib.dump(
    best_model,
    model_path,
    compress=3
)

results_path = (
    MODEL_DIR / "model_comparison_final_candidate.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("Candidate Model Saved:", model_path)
print("Candidate Comparison Saved:", results_path)


# Save comparison report

results_path = (
    MODEL_DIR / "model_comparison_candidate.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("Candidate Model Saved:", model_path)
print("Candidate Comparison Saved:", results_path)





# Save comparison report

results_path = (
    MODEL_DIR / "model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# =====================================================
# STEP 12: FINAL RESULT
# =====================================================

print("\n" + "=" * 55)

print("          FINAL MODEL RESULT")

print("=" * 55)

print("Best Model:", best_model_name)

print("Best Macro F1 Score:", round(best_score, 4))

print("Model Saved At:", model_path)

print("Comparison Report:", results_path)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

print("=" * 55)
