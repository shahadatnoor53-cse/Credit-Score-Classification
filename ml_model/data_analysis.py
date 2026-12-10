
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load training data
train_path = BASE_DIR / "dataset" / "train.csv"

df = pd.read_csv(train_path, low_memory=False)

# 1. Dataset shape
print("\n===== DATASET SHAPE =====")
print(df.shape)

# 2. First five records
print("\n===== FIRST FIVE RECORDS =====")
print(df.head())

# 3. Dataset information
print("\n===== DATASET INFORMATION =====")
df.info()

# 4. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum().sort_values(ascending=False))

# 5. Credit score distribution
print("\n===== CREDIT SCORE DISTRIBUTION =====")
print(df["Credit_Score"].value_counts())

# 6. Duplicate records
print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

# 7. Target percentage
print("\n===== TARGET PERCENTAGE =====")
print(df["Credit_Score"].value_counts(normalize=True) * 100)

print("\nData Analysis Completed!")
