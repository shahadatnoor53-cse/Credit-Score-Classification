
import pandas as pd

df = pd.read_csv(
    "dataset/cleaned/train_clean.csv"
)

poor = df[df["Credit_Score"] == "Poor"]

print("Total Poor Customers:", len(poor))

sample = poor.dropna(
    subset=["Credit_Score"]
).iloc[0]

print("\nREAL POOR CUSTOMER PROFILE:\n")
print(sample.to_string())
