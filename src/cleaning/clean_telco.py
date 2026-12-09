import pandas as pd
import numpy as np
import os

from src.config import data, processed, result, files

df = pd.read_csv(
    os.path.join(data, files["customer"])
)

print("Original shape:", df.shape)

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"[^a-z0-9]+", "_", regex=True)
)

df = df.rename(
    columns={"customerid": "customer_id"}
)

missing_before = df.isna().sum()

df = df.drop_duplicates().copy()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip().replace("", np.nan)

df = df.dropna(subset=["customer_id"])

df = df[
    df["customer_id"].astype(str).str.strip() != ""
]

assert df["customer_id"].is_unique

nonnegative_columns = [
    "age",
    "tenure",
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "total_spend",
    "last_interaction"
]

for col in nonnegative_columns:
    if col in df.columns:
        df.loc[df[col] < 0, col] = np.nan

assert df["churn"].isin([0, 1]).all()

quality = pd.DataFrame({
    "missing_before": missing_before,
    "missing_after": df.isna().sum()
})

quality.to_csv(
    os.path.join(result, "metrics", "customer_quality.csv")
)

df.to_csv(
    os.path.join(processed, "customer_clean.csv"),
    index=False
)

print("Cleaned shape:", df.shape)
print(df.isna().sum())
print("Churn rate:", df["churn"].mean())