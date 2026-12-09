
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

from src.config import result

metrics = pd.read_csv(
    os.path.join(result, "metrics", "all_models.csv")
)

datasets = ["business", "customer"]
models = ["lr", "dt", "rf"]

feature_sets = [
    "static",
    "behavioral",
    "combined",
    "combined_engineered"
]


def save_figure(filename, title, xlabel, ylabel):

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(result, "figures", filename))
    plt.close()


for dataset in datasets:

    subset = metrics[metrics["dataset"] == dataset]

    for metric in ["f1", "recall", "roc_auc"]:

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=subset,
            x="feature_set",
            y=metric,
            hue="model",
            order=feature_sets,
            hue_order=models
        )

        plt.xticks(rotation=15)
        plt.ylim(0, 1)

        save_figure(
            f"{dataset}_{metric}.png",
            f"{dataset}: {metric} Comparison",
            "Feature Set", metric
        )

    for model in models:

        predictions = {}

        for feature in feature_sets:

            filename = f"{dataset}_{feature}_{model}.csv"

            predictions[feature] = pd.read_csv(
                os.path.join(result, "predictions", filename)
            )

        plt.figure(figsize=(8, 6))

        for feature, df in predictions.items():

            fpr, tpr, _ = roc_curve(
                df["actual"], df["probability"]
            )

            plt.plot(fpr, tpr, label=feature)

        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.legend()

        save_figure(
            f"{dataset}_{model}_roc.png",
            f"{dataset}: {model} ROC Curves",
            "False Positive Rate", "True Positive Rate"
        )

        plt.figure(figsize=(8, 6))

        for feature, df in predictions.items():

            precision, recall, _ = precision_recall_curve(
                df["actual"], df["probability"]
            )

            plt.plot(recall, precision, label=feature)

        plt.axhline(
            predictions["static"]["actual"].mean(),
            linestyle="--",
            color="gray",
            label="Baseline"
        )

        plt.legend()

        save_figure(
            f"{dataset}_{model}_pr.png",
            f"{dataset}: {model} Precision-Recall",
            "Recall", "Precision"
        )

        df = predictions["combined_engineered"]

        ConfusionMatrixDisplay.from_predictions(
            df["actual"],
            df["prediction"],
            labels=[0, 1],
            display_labels=["Retained", "Churned"]
        )

        save_figure(
            f"{dataset}_{model}_confusion.png",
            f"{dataset}: {model} Confusion Matrix",
            "Predicted", "Actual"
        )


benchmarks = [
    (
        "sql_benchmark",
        "indexed",
        "SQL Query Performance Before and After Indexing"
    ),
    (
        "materialized_benchmark",
        "mode",
        "Live Queries vs. Materialized Views"
    )
]

for filename, hue, title in benchmarks:

    path = os.path.join(result, "metrics", f"{filename}.csv")

    if os.path.exists(path):

        benchmark = pd.read_csv(path)

        plt.figure(figsize=(8, 6))

        sns.barplot(
            data=benchmark,
            x="dataset",
            y="time_ms",
            hue=hue
        )

        save_figure(
            f"{filename}.png",
            title,
            "Dataset", "Execution Time (ms)"
        )

print("All performance figures generated")
