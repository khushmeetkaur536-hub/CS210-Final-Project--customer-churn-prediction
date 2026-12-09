import os
import pandas as pd
import matplotlib.pyplot as plt

from src.config import result

datasets = ["business", "customer"]
models = ["dt", "rf"]

for dataset in datasets:

    for model in models:

        filename = (
            f"{dataset}_combined_engineered_"
            f"{model}_importance"
        )

        importance = pd.read_csv(
            os.path.join(
                result,
                "metrics",
                f"{filename}.csv"
            )
        )

        importance = importance.sort_values(
            "importance",
            ascending=False
        )

        top_features = importance.head(12)

        top_features = top_features.sort_values(
            "importance",
            ascending=True
        )

        plt.figure(figsize=(10, 6))

        plt.barh(
            top_features["feature"],
            top_features["importance"]
        )

        plt.title(
            f"{dataset}: {model} Feature Importance"
        )

        plt.xlabel("Feature Importance")
        plt.ylabel("Feature")
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                result,
                "figures",
                f"{filename}.png"
            )
        )

        plt.close()

        print("\nDataset:", dataset)
        print("Model:", model)
        print(importance.head(10))

print("Feature importance analysis completed")