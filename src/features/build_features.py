import os
import pandas as pd
import numpy as np

from src.config import (
    processed,
    static_columns_master,
    behavioral_columns_master,
    madelater_columns
)


def ratio(df, numerator, denominator):

    return (
        df[numerator]
        / df[denominator].replace(0, np.nan)
    )


for name in ["business", "customer"]:

    df = pd.read_csv(
        os.path.join(processed, f"{name}_joined.csv"),
        dtype={"customer_id": str}
    )

    if name == "business":

        df["revenue_per_month"] = ratio(
            df,
            "total_revenue",
            "tenure_months"
        )

        df["tickets_per_login"] = ratio(
            df,
            "support_tickets",
            "monthly_logins"
        )

    else:

        df["spend_per_month"] = ratio(
            df,
            "total_spend",
            "tenure"
        )

        df["calls_per_usage"] = ratio(
            df,
            "support_calls",
            "usage_frequency"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    required_columns = (
        ["customer_id"]
        + static_columns_master[name]
        + behavioral_columns_master[name]
        + madelater_columns[name]
        + ["churn"]
    )

    df = df[required_columns]

    assert df["customer_id"].is_unique
    assert df["churn"].isin([0, 1]).all()

    df.to_csv(
        os.path.join(processed, f"{name}_model.csv"),
        index=False
    )

    print("Dataset:", name)
    print("Model dataset shape:", df.shape)

print("Feature engineering completed")