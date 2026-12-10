
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset
data_path = BASE_DIR / "dataset" / "cleaned" / "train_clean.csv"

df = pd.read_csv(data_path)

# Output folder
output_dir = BASE_DIR / "outputs" / "eda"
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("Dataset Shape:", df.shape)

# 1. Credit Score Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Credit_Score",
    order=["Good", "Standard", "Poor"]
)

plt.title("Credit Score Distribution")
plt.xlabel("Credit Score")
plt.ylabel("Number of Customers")

plt.savefig(output_dir / "credit_score_distribution.png")
plt.show()


# 2. Missing Values
missing = (
    df.isnull().sum()
    .sort_values(ascending=False)
)

missing = missing[missing > 0]

if not missing.empty:

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=missing.values,
        y=missing.index
    )

    plt.title("Missing Values by Feature")
    plt.xlabel("Missing Count")
    plt.ylabel("Features")

    plt.tight_layout()
    plt.savefig(output_dir / "missing_values.png")
    plt.show()

else:
    print("No missing values found!")


# 3. Age Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=30,
    kde=True
)

plt.title("Customer Age Distribution")

plt.savefig(output_dir / "age_distribution.png")
plt.show()


# 4. Annual Income vs Credit Score
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Credit_Score",
    y="Annual_Income",
    showfliers=False
)

plt.title("Annual Income vs Credit Score")

plt.savefig(output_dir / "income_vs_score.png")
plt.show()


# 5. Correlation Heatmap
numeric_df = df.select_dtypes(
    include=["number"]
)

# Remove identifiers from correlation analysis
numeric_df = numeric_df.drop(
    columns=["ID"],
    errors="ignore"
)

plt.figure(figsize=(14, 9))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    annot=False
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(output_dir / "correlation_heatmap.png")
plt.show()


print("\nEDA Completed Successfully!")
print("Charts saved at:", output_dir)
