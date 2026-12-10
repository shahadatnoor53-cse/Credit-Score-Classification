
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load datasets
train = pd.read_csv(
    BASE_DIR / "dataset" / "train.csv",
    low_memory=False
)

test = pd.read_csv(
    BASE_DIR / "dataset" / "test.csv",
    low_memory=False
)

print("Original Training Shape:", train.shape)
print("Original Testing Shape:", test.shape)


# Step 1: Remove unnecessary spaces
for df in [train, test]:
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()


# Step 2: Convert numeric columns
numeric_columns = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance"
]

for df in [train, test]:

    for col in numeric_columns:

        # Remove invalid underscore patterns
        values = df[col].astype("string").str.strip()

        values = values.mask(
            values.str.fullmatch(r"__.*__", na=False)
        )

        values = values.str.replace(
            r"_$", "", regex=True
        )

        df[col] = pd.to_numeric(
            values, errors="coerce"
        )


# Step 3: Handle invalid numeric values
for df in [train, test]:

    # Age must be within a reasonable range
    df.loc[
        (df["Age"] < 18) | (df["Age"] > 100),
        "Age"
    ] = np.nan

    # Negative values are invalid for these features
    non_negative_columns = [
        "Annual_Income",
        "Monthly_Inhand_Salary",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "Interest_Rate",
        "Num_of_Loan",
        "Num_of_Delayed_Payment",
        "Num_Credit_Inquiries",
        "Outstanding_Debt",
        "Total_EMI_per_month",
        "Amount_invested_monthly"
    ]

    for col in non_negative_columns:
        df.loc[df[col] < 0, col] = np.nan

    # Invalid credit mix
    df["Credit_Mix"] = df["Credit_Mix"].replace(
        "_", np.nan
    )

    # Invalid occupation
    df["Occupation"] = df["Occupation"].replace(
        "_______", np.nan
    )

    # Invalid payment behaviour
    df["Payment_Behaviour"] = df[
        "Payment_Behaviour"
    ].replace("!@9#%8", np.nan)

    # Invalid loan type
    df["Type_of_Loan"] = df[
        "Type_of_Loan"
    ].replace("_", np.nan)


# Step 4: Convert credit history age into months
def convert_credit_history(value):

    if pd.isna(value):
        return np.nan

    try:
        years = int(value.split(" Years")[0])
        months = int(
            value.split("and ")[1].split(" Months")[0]
        )

        return years * 12 + months

    except (ValueError, IndexError):
        return np.nan


for df in [train, test]:

    df["Credit_History_Age"] = df[
        "Credit_History_Age"
    ].apply(convert_credit_history)


# Step 5: Clean target column
train["Credit_Score"] = train[
    "Credit_Score"
].str.strip()

train = train[
    train["Credit_Score"].isin(
        ["Good", "Standard", "Poor"]
    )
].copy()


# Step 6: Save cleaned datasets
output_dir = BASE_DIR / "dataset" / "cleaned"
output_dir.mkdir(parents=True, exist_ok=True)

train.to_csv(
    output_dir / "train_clean.csv",
    index=False
)

test.to_csv(
    output_dir / "test_clean.csv",
    index=False
)


# Step 7: Show cleaning report
print("\n===== CLEANING REPORT =====")

print("Clean Training Shape:", train.shape)
print("Clean Testing Shape:", test.shape)

print("\nMissing Values in Training:")
print(
    train.isnull().sum().sort_values(
        ascending=False
    ).head(15)
)

print("\nCredit Score Distribution:")
print(train["Credit_Score"].value_counts())

print("\nCleaned datasets saved successfully!")
