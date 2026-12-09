import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import train_test_split

from src.models.model_utils import (
    cross_validation,
    get_feature_sets
)

from src.config import processed, result

results = []

depths = [2, 4, 6, 8, 12, None]

for name in ["business", "customer"]:

    df = pd.read_csv(
        os.path.join(processed, f"{name}_model.csv"),
        dtype={"customer_id": str}
    )

    df = df.sort_values("customer_id")
    df = df.reset_index(drop=True)

    target = df["churn"].astype(int)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.30,
        random_state=42,
        stratify=target
    )

    columns = get_feature_sets(name)["combined"]

    train_features = df[columns].iloc[train_idx]
    train_target = target.iloc[train_idx]

    for depth in depths:

        model = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )

        scores = cross_validation(
            model,
            train_features,
            train_target
        )

        results.append({
            "dataset": name,
            "depth": str(depth),
            "cv_mean": np.mean(scores),
            "cv_std": np.std(scores)
        })

        print(
            name,
            "Depth:", depth,
            "Mean AUC:", np.mean(scores)
        )

depth_results = pd.DataFrame(results)

depth_results.to_csv(
    os.path.join(result, "metrics", "tree_depth.csv"),
    index=False
)

for name in ["business", "customer"]:

    subset = depth_results[
        depth_results["dataset"] == name
    ]

    plt.figure(figsize=(8, 5))

    plt.errorbar(
        subset["depth"],
        subset["cv_mean"],
        yerr=subset["cv_std"],
        marker="o",
        capsize=4
    )

    plt.title(f"{name}: Decision Tree Depth Analysis")
    plt.xlabel("Maximum Depth")
    plt.ylabel("Cross-Validation ROC AUC")
    plt.tight_layout()

    plt.savefig(
        os.path.join(result, "figures", f"{name}_tree_depth.png")
    )

    plt.close()

print("Decision tree depth analysis completed")