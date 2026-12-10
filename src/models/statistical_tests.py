import os
import numpy as np
import pandas as pd

from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score
from src.config import result

rng = np.random.default_rng(42)

results = []

datasets = ["business", "customer"]
models = ["lr", "dt", "rf"]

comparisons = [
    ("static", "combined"),
    ("combined", "combined_engineered")
]

def load_predictions(dataset, feature, model):

    return pd.read_csv(
        os.path.join(
            result, "predictions",
            f"{dataset}_{feature}_{model}.csv"
        ),
        dtype={"customer_id": str}
    )

for model in models:

    cv = pd.read_csv(
        os.path.join(result, "metrics", f"{model}_cv.csv")
    )

    for dataset in datasets:

        folds = cv[cv["dataset"] == dataset].pivot(
            index="fold",
            columns="feature_set",
            values="roc_auc"
        )

        for baseline, enhanced in comparisons:

            baseline_predictions = load_predictions(
                dataset, baseline, model
            )

            enhanced_predictions = load_predictions(
                dataset, enhanced, model
            )

            merged = baseline_predictions.merge(
                enhanced_predictions,
                on="customer_id",
                suffixes=("_baseline", "_enhanced"),
                validate="one_to_one"
            )

            assert len(merged) == len(baseline_predictions) == len(enhanced_predictions)

            assert (
                merged["actual_baseline"] == merged["actual_enhanced"]
            ).all()

            actual = merged["actual_baseline"].to_numpy()
            baseline_prob = merged["probability_baseline"].to_numpy()
            enhanced_prob = merged["probability_enhanced"].to_numpy()

            baseline_auc = roc_auc_score(actual, baseline_prob)
            enhanced_auc = roc_auc_score(actual, enhanced_prob)

            observed_difference = enhanced_auc - baseline_auc

            positive = np.flatnonzero(actual == 1)
            negative = np.flatnonzero(actual == 0)

            bootstrap_differences = []

            for i in range(1000):

                indices = np.concatenate([
                    rng.choice(positive, size=len(positive), replace=True),
                    rng.choice(negative, size=len(negative), replace=True)
                ])

                difference = (
                    roc_auc_score(actual[indices], enhanced_prob[indices])
                    - roc_auc_score(actual[indices], baseline_prob[indices])
                )

                bootstrap_differences.append(difference)

            lower, upper = np.quantile(
                bootstrap_differences, [0.025, 0.975]
            )

            t_statistic, p_value = ttest_rel(
                folds[enhanced], folds[baseline]
            )

            results.append({
                "dataset": dataset,
                "model": model,
                "baseline": baseline,
                "enhanced": enhanced,
                "baseline_auc": baseline_auc,
                "enhanced_auc": enhanced_auc,
                "auc_difference": observed_difference,
                "ci_low": lower,
                "ci_high": upper,
                "paired_t": t_statistic,
                "p_value": p_value
            })

            print(dataset, model, baseline, "vs.", enhanced)
            print("AUC difference:", observed_difference)
            print("95% confidence interval:", lower, upper)
            print("Paired t-test p-value:", p_value)

final_results = pd.DataFrame(results)

final_results.to_csv(
    os.path.join(result, "metrics", "statistical_tests.csv"),
    index=False
)

print("Statistical analysis completed")
