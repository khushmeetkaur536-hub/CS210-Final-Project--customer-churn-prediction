import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.config import processed, result

df = pd.read_csv(
    os.path.join(processed, "customer_clean.csv")
)

print(df.describe())

df.describe(include="all").to_csv(
    os.path.join(result, "metrics", "customer_summary.csv")
)

sns.countplot(
    data=df,
    x="churn",
    color="steelblue"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(
    os.path.join(result, "figures", "customer_churn.png")
)

plt.close()

numerical = df.select_dtypes(include="number")

numerical = numerical.drop(
    columns=["customer_id"],
    errors="ignore"
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    numerical.corr(),
    cmap="coolwarm",
    center=0
)

plt.title("Customer Dataset Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    os.path.join(result, "figures", "customer_correlation.png")
)

plt.close()

columns = [
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "last_interaction"
]

for col in columns:

    sns.boxplot(
        data=df,
        x="churn",
        y=col,
        color="steelblue"
    )

    plt.title(f"{col} vs. Churn")
    plt.tight_layout()

    plt.savefig(
        os.path.join(result, "figures", f"customer_{col}.png")
    )

    plt.close()

contract_churn = df.groupby(
    "contract_length"
)["churn"].mean()

contract_churn.plot(kind="bar")

plt.title("Churn Rate by Contract Length")
plt.ylabel("Churn Rate")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(result, "figures", "customer_contract.png")
)

plt.close()

subscription_churn = df.groupby(
    "subscription_type"
)["churn"].mean()

subscription_churn.plot(kind="bar")

plt.title("Churn Rate by Subscription Type")
plt.ylabel("Churn Rate")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(result, "figures", "customer_subscription.png")
)

plt.close()

final_mean = df.groupby("churn")[columns].mean()

final_mean.to_csv(
    os.path.join(result, "metrics", "customer_behavior_summary.csv")
)

print(final_mean)