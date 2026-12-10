import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from src.config import processed
from src.models.model_utils import get_feature_sets, preprocess


def train_predictor(dataset, model_name):
    data = pd.read_csv(os.path.join(processed, f"{dataset}_model.csv"),
                       dtype={"customer_id": str})
    data = data.sort_values("customer_id").reset_index(drop=True)
    target = data["churn"].astype(int)
    train_idx, _ = train_test_split(np.arange(len(data)), test_size=0.30,
                                    random_state=42, stratify=target)
    columns = get_feature_sets(dataset)["combined"]
    training = data[columns].iloc[train_idx]
    train_data, _, _ = preprocess(training, training.iloc[:1])

    if model_name == "lr":
        model = LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=42)
    elif model_name == "dt":
        model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=10,
                                       class_weight="balanced", random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=100, max_depth=12,
                                       min_samples_leaf=5, class_weight="balanced",
                                       random_state=42, n_jobs=2)

    model.fit(train_data, target.iloc[train_idx])
    return model, training


def predict_customer(model, training, customer):
    row = pd.DataFrame([customer], columns=training.columns)
    _, transformed, _ = preprocess(training, row)
    return int(model.predict(transformed)[0]), float(model.predict_proba(transformed)[0, 1])


def choose(prompt, options):
    while True:
        value = input(f"{prompt} ({'/'.join(options)}): ").strip().lower()
        if value in options:
            return value
        print("Please choose one of the listed options.")


def main():
    print("Customer Churn Predictor")
    dataset = choose("Dataset", ["business", "customer"])
    model_name = choose("Model", ["lr", "dt", "rf"])
    print("Training model...")
    model, training = train_predictor(dataset, model_name)
    if dataset == "customer":
        print("Note: This dataset has unusually high tree-model performance. External validity is unverified.")

    while True:
        customer = {}
        print("\nEnter a hypothetical customer profile.")
        print("Press Enter to use the displayed default.")
        for col in training.columns:
            values = training[col].dropna()
            if pd.api.types.is_numeric_dtype(values):
                low, high = values.min(), values.max()
                integer = np.allclose(values, np.round(values))
                default = int(round(values.median())) if integer else float(values.median())
                while True:
                    raw = input(f"{col} ({low} to {high}) [{default}]: ").strip()
                    try:
                        value = float(raw) if raw else default
                        if low <= value <= high and (not integer or value == int(value)):
                            customer[col] = int(value) if integer else value
                            break
                    except ValueError:
                        pass
                    print("Enter a valid number within the displayed range.")
            else:
                options = sorted(values.astype(str).unique())
                default = str(values.mode().iloc[0])
                while True:
                    value = input(f"{col} ({', '.join(options)}) [{default}]: ").strip()
                    matches = [x for x in options if x.lower() == (value or default).lower()]
                    if matches:
                        customer[col] = matches[0]
                        break
                    print("Choose one of the listed categories.")

        prediction, score = predict_customer(model, training, customer)
        print("\nPrediction:", "Churned" if prediction else "Retained")
        print(f"Model churn score: {score:.2%}")
        print("This is an uncalibrated model score, not a guaranteed future outcome.")
        if choose("Predict another customer?", ["yes", "no"]) == "no":
            break


if __name__ == "__main__":
    main()