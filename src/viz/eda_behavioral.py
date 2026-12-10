import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.config import processed, result

df = pd.read_csv(os.path.join(processed, "business_clean.csv"))

print(df.describe())

df.describe(include="all").to_csv(
    os.path.join(result, "metrics", "business_summary.csv")
)

sns.countplot(data=df, x="churn", color="steelblue")
plt.title("Business Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(os.path.join(result, "figures", "business_churn.png"))
plt.close()

numerical = df.select_dtypes(include="number")
numerical = numerical.drop(
    columns=["customer_id"],
    errors="ignore"
)

plt.figure(figsize=(14, 10))
sns.heatmap(numerical.corr(), cmap="coolwarm", center=0)
plt.title("Business Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(result, "figures", "business_correlation.png"))
plt.close()

columns = [
    "monthly_logins",
    "weekly_active_days",
    "support_tickets",
    "payment_failures",
    "csat_score",
    "nps_score",
    "last_login_days_ago",
    "usage_growth_rate"
]
for col in columns:

    sns.boxplot(data=df, x="churn", y=col, color="steelblue")
    plt.title(f"{col} vs. Churn")
    plt.tight_layout()

    plt.savefig(
        os.path.join(result, "figures", "business_" + col + ".png")
    )
    plt.close()

contract_churn = df.groupby("contract_type")["churn"].mean()

contract_churn.plot(kind="bar")
plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(result, "figures/business_contract.png"))
plt.close()

segment_churn = df.groupby("customer_segment")["churn"].mean()

segment_churn.plot(kind="bar")
plt.title("Churn Rate by Customer Segment")
plt.ylabel("Churn Rate")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(result, "figures", "business_segment.png"))
plt.close()

final_mean = df.groupby("churn")[columns].mean()

print(final_mean)

final_mean.to_csv(
    os.path.join(result, "metrics/business_behavior_summary.csv")
)