import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.model_selection import train_test_split

from src.models.model_utils import (
    preprocess,
    get_feature_sets
)

from src.config import processed, result

for name in ["business", "customer"]:

    df = pd.read_csv(
        os.path.join(processed, f"{name}_model.csv"),
        dtype={"customer_id": str}
    )

    df = df.sort_values("customer_id")
    df = df.reset_index(drop=True)

    target = df["churn"].astype(int)

    train_idx, test_idx = train_test_split(
        range(len(df)),
        test_size=0.30,
        random_state=42,
        stratify=target
    )

    columns = get_feature_sets(name)[
        "combined_engineered"
    ]

    features = df[columns]

    train_features = features.iloc[train_idx]
    test_features = features.iloc[test_idx]

    train_target = target.iloc[train_idx]

    train_features, test_features, feature_names = preprocess(
        train_features,
        test_features
    )

    model = DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    )

    model.fit(train_features, train_target)

    plt.figure(figsize=(22, 10))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["Retained", "Churned"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.title(f"{name}: Decision Tree")
    plt.tight_layout()

    plt.savefig(
        os.path.join(result, "figures", f"{name}_tree.png"),
        dpi=200
    )

    plt.close()

    rules = export_text(
        model,
        feature_names=feature_names,
        max_depth=8
    )

    with open(
        os.path.join(result, "metrics", f"{name}_tree_rules.txt"),
        "w"
    ) as f:
        f.write(rules)

    print("Decision tree generated for", name)

print("Decision tree visualizations completed")