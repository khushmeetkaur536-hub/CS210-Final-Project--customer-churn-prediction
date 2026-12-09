import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import processed, result

datasets = {
    "business": {
        "segment": "customer_segment",
        "contract": "contract_type",
        "support": "support_tickets",
        "payment": "payment_failures",
        "usage": "monthly_logins"
    },

    "customer": {
        "segment": "subscription_type",
        "contract": "contract_length",
        "support": "support_calls",
        "payment": "payment_delay",
        "usage": "usage_frequency"
    }
}

for name, columns in datasets.items():

    df = pd.read_csv(
        os.path.join(processed, f"{name}_model.csv")
    )

    segment = columns["segment"]
    contract = columns["contract"]
    support = columns["support"]
    payment = columns["payment"]
    usage = columns["usage"]

    summary = df.groupby(
        [segment, contract]
    ).agg(
        customers=("churn", "size"),
        churn_rate=("churn", "mean"),
        avg_support=(support, "mean"),
        avg_payment_friction=(payment, "mean"),
        avg_usage=(usage, "mean")
    ).reset_index()

    summary.to_csv(
        os.path.join(result, "metrics", f"{name}_segments.csv"),
        index=False
    )

    print(summary)

    churn_heatmap = summary.pivot(
        index=segment,
        columns=contract,
        values="churn_rate"
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        churn_heatmap,
        annot=True,
        fmt=".1%",
        cmap="YlOrRd",
        vmin=0,
        vmax=1
    )

    plt.title(f"{name}: Churn Rate by Customer Segment")
    plt.tight_layout()

    plt.savefig(
        os.path.join(result, "figures", f"{name}_segments.png")
    )

    plt.close()

    behavior = df.groupby(
        [segment, "churn"]
    ).agg(
        customers=("churn", "size"),
        avg_support=(support, "mean"),
        avg_payment_friction=(payment, "mean"),
        avg_usage=(usage, "mean")
    ).reset_index()

    behavior.to_csv(
        os.path.join(
            result,
            "metrics",
            f"{name}_segment_behavior.csv"
        ),
        index=False
    )

    for metric in [
        "avg_support",
        "avg_payment_friction",
        "avg_usage"
    ]:

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=behavior,
            x=segment,
            y=metric,
            hue="churn"
        )

        plt.title(
            f"{name}: {metric} by Customer Segment"
        )

        plt.xlabel("Customer Segment")
        plt.ylabel(metric)
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                result,
                "figures",
                f"{name}_segment_{metric}.png"
            )
        )

        plt.close()

print("Customer segment analysis completed")