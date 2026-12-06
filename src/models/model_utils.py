import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.base import clone

from src.config import (
    static_columns_master,
    behavioral_columns_master,
    madelater_columns,
    processed,
    result
)

def preprocess(train_features, test_features):

    train_features = train_features.copy()
    test_features = test_features.copy()

    numerical = train_features.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = [
        col for col in train_features.columns
        if col not in numerical
    ]

    for col in numerical:

        median = train_features[col].median()

        if pd.isna(median):
            median = 0

        train_features[col] = train_features[col].fillna(median)
        test_features[col] = test_features[col].fillna(median)

    scaler = StandardScaler()

    train_num = scaler.fit_transform(
        train_features[numerical]
    )

    test_num = scaler.transform(
        test_features[numerical]
    )

    for col in categorical:

        train_features[col] = (
            train_features[col].fillna("Unknown").astype(str)
        )

        test_features[col] = (
            test_features[col].fillna("Unknown").astype(str)
        )
    if len(categorical) > 0:

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        train_cat = encoder.fit_transform(
            train_features[categorical]
        )

        test_cat = encoder.transform(
            test_features[categorical]
        )
        train_data = np.concatenate(
            [train_num, train_cat],
            axis=1
        )

        test_data = np.concatenate(
            [test_num, test_cat],
            axis=1
        )

        feature_names = numerical + list(
            encoder.get_feature_names_out(categorical)
        )

    else:

        train_data = train_num
        test_data = test_num

        feature_names = numerical

    return train_data, test_data, feature_names

def get_feature_sets(name):

    return {
        "static": static_columns_master[name],

        "behavioral": behavioral_columns_master[name],

        "combined": (
            static_columns_master[name]
            + behavioral_columns_master[name]
        ),

        "combined_engineered": (
            static_columns_master[name]
            + behavioral_columns_master[name]
            + madelater_columns[name]
        )
    }

def evaluate_model(actual, predictions, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(
            actual, predictions
        ),

        "precision": precision_score(
            actual, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            actual, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            actual, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            actual, probabilities
        ),

        "average_precision": average_precision_score(
            actual, probabilities
        ),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def cross_validation(model, features, target):

    kfold = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = []

    for train_index, val_index in kfold.split(features, target):

        train_features = features.iloc[train_index]
        val_features = features.iloc[val_index]

        train_target = target.iloc[train_index]
        val_target = target.iloc[val_index]

        # Preprocess each fold independently
        train_features, val_features, names = preprocess(
            train_features,
            val_features
        )

        fold_model = clone(model)

        fold_model.fit(train_features, train_target)

        probabilities = fold_model.predict_proba(
            val_features
        )[:, 1]

        score = roc_auc_score(
            val_target,
            probabilities
        )

        scores.append(score)

    return scores


def train_models(model, model_name):

    results = []
    cv_results = []

    for dataset in ["business", "customer"]:

        data = pd.read_csv(
            os.path.join(processed, f"{dataset}_model.csv"),
            dtype={"customer_id": str}
        )

        data = data.sort_values("customer_id")
        data = data.reset_index(drop=True)

        target = data["churn"].astype(int)

        # Consistent 70/30 train-test split
        train_idx, test_idx = train_test_split(
            np.arange(len(data)),
            test_size=0.30,
            random_state=42,
            stratify=target
        )

        feature_sets = get_feature_sets(dataset)

        for feature_set, columns in feature_sets.items():

            features = data[columns]

            train_features = features.iloc[train_idx]
            test_features = features.iloc[test_idx]

            train_target = target.iloc[train_idx]
            test_target = target.iloc[test_idx]

            # Cross-validation on training data
            scores = cross_validation(
                model,
                train_features,
                train_target
            )

            for i in range(len(scores)):

                cv_results.append({
                    "dataset": dataset,
                    "feature_set": feature_set,
                    "model": model_name,
                    "fold": i + 1,
                    "roc_auc": scores[i]
                })

            # Preprocess training and testing data
            train_features, test_features, feature_names = preprocess(
                train_features,
                test_features
            )

            # Train a fresh model
            fitted_model = clone(model)

            fitted_model.fit(train_features, train_target)

            predictions = fitted_model.predict(test_features)

            probabilities = fitted_model.predict_proba(
                test_features
            )[:, 1]

            # Evaluate model performance
            metrics = evaluate_model(
                test_target,
                predictions,
                probabilities
            )

            metrics["dataset"] = dataset
            metrics["feature_set"] = feature_set
            metrics["model"] = model_name
            metrics["cv_mean"] = np.mean(scores)
            metrics["cv_std"] = np.std(scores)

            metrics["majority_baseline"] = max(
                test_target.mean(),
                1 - test_target.mean()
            )

            results.append(metrics)

            # Save test predictions
            prediction_data = pd.DataFrame({
                "customer_id":
                    data["customer_id"].iloc[test_idx].values,

                "actual": test_target.values,

                "prediction": predictions,

                "probability": probabilities
            })

            filename = (
                f"{dataset}_{feature_set}_{model_name}"
            )

            prediction_data.to_csv(
                os.path.join(result, "predictions", f"{filename}.csv"),
                index=False
            )

            if hasattr(fitted_model, "feature_importances_"):

                importance = pd.DataFrame({
                    "feature": feature_names,

                    "importance":
                        fitted_model.feature_importances_
                })

                importance = importance.sort_values(
                    "importance",
                    ascending=False
                )

                importance.to_csv(
                    os.path.join(result, "metrics", f"{filename}_importance.csv"),
                    index=False
                )

            print(
                dataset,
                feature_set,
                model_name,
                "AUC:",
                round(metrics["roc_auc"], 4)
            )
    
    pd.DataFrame(results).to_csv(
        os.path.join(result, "metrics", f"{model_name}_metrics.csv"),
        index=False
    )

    pd.DataFrame(cv_results).to_csv(
        os.path.join(result, "metrics", f"{model_name}_cv.csv"),
        index=False
    )