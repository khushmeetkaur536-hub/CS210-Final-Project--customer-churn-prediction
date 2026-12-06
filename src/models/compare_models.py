
import os
import pandas as pd

from src.config import result

lr = pd.read_csv(
    os.path.join(result, "metrics", "lr_metrics.csv")
)

dt = pd.read_csv(
    os.path.join(result, "metrics", "dt_metrics.csv")
)

rf = pd.read_csv(
    os.path.join(result, "metrics", "rf_metrics.csv")
)

results = pd.concat(
    [lr, dt, rf],
    ignore_index=True
)

results.to_csv(
    os.path.join(result, "metrics", "all_models.csv"),
    index=False
)

static = results[
    results["feature_set"] == "static"
]

combined = results[
    results["feature_set"] == "combined"
]

comparison = static.merge(
    combined,
    on=["dataset", "model"],
    suffixes=("_static", "_combined")
)

comparison["auc_improvement"] = (
    comparison["roc_auc_combined"]
    - comparison["roc_auc_static"]
)

comparison["recall_improvement"] = (
    comparison["recall_combined"]
    - comparison["recall_static"]
)

comparison["f1_improvement"] = (
    comparison["f1_combined"]
    - comparison["f1_static"]
)

comparison["average_precision_improvement"] = (
    comparison["average_precision_combined"]
    - comparison["average_precision_static"]
)

columns = [
    "dataset",
    "model",
    "auc_improvement",
    "recall_improvement",
    "f1_improvement",
    "average_precision_improvement"
]

print(comparison[columns])

comparison[columns].to_csv(
    os.path.join(
        result,
        "metrics",
        "feature_improvements.csv"
    ),
    index=False
)

engineered = results[
    results["feature_set"] == "combined_engineered"
]

engineered_comparison = combined.merge(
    engineered,
    on=["dataset", "model"],
    suffixes=("_combined", "_engineered")
)

engineered_comparison["auc_improvement"] = (
    engineered_comparison["roc_auc_engineered"]
    - engineered_comparison["roc_auc_combined"]
)

engineered_comparison[
    ["dataset", "model", "auc_improvement"]
].to_csv(
    os.path.join(
        result,
        "metrics",
        "engineered_improvements.csv"
    ),
    index=False
)

for dataset in ["business", "customer"]:

    subset = results[
        results["dataset"] == dataset
    ]

    print("\nDataset:", dataset)

    print(
        subset[
            [
                "model",
                "feature_set",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision"
            ]
        ].sort_values(
            "roc_auc",
            ascending=False
        )
    )