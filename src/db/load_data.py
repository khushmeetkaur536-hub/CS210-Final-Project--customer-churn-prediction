import os
import pandas as pd
import psycopg2

from src.config import root, processed
from src.config import static_columns_master, behavioral_columns_master


def connect():

    return psycopg2.connect(
        os.environ.get(
            "DATABASE_URL",
            "dbname=churn_project"
        )
    )


def insert_data(cursor, table, df):

    df = df.astype(object)
    df = df.where(pd.notna(df), None)

    columns = ", ".join(df.columns)

    placeholders = ", ".join(
        ["%s"] * len(df.columns)
    )

    query = f"""
        INSERT INTO {table} ({columns})
        VALUES ({placeholders})
    """

    cursor.executemany(
        query,
        df.values.tolist()
    )


def load_dataset(cursor, name):

    df = pd.read_csv(
        os.path.join(processed, f"{name}_clean.csv"),
        dtype={"customer_id": str}
    )

    customers = df[
        ["customer_id"] + static_columns_master[name]
    ]

    behavior = df[
        ["customer_id"] + behavioral_columns_master[name]
    ]

    outcomes = df[
        ["customer_id", "churn"]
    ]

    cursor.execute(
        f"DELETE FROM {name}_outcomes"
    )

    cursor.execute(
        f"DELETE FROM {name}_behavior"
    )

    cursor.execute(
        f"DELETE FROM {name}_customers"
    )

    insert_data(
        cursor,
        f"{name}_customers",
        customers
    )

    insert_data(
        cursor,
        f"{name}_behavior",
        behavior
    )

    insert_data(
        cursor,
        f"{name}_outcomes",
        outcomes
    )

    print(f"Loaded {name}: {len(df)} customers")


if __name__ == "__main__":

    conn = connect()
    cursor = conn.cursor()

    with open(os.path.join(root, "sql", "schema.sql")) as f:
        cursor.execute(f.read())

    load_dataset(cursor, "business")
    load_dataset(cursor, "customer")

    with open(os.path.join(root, "sql", "views.sql")) as f:
        cursor.execute(f.read())

    with open(os.path.join(root, "sql", "indexes.sql")) as f:
        cursor.execute(f.read())

    conn.commit()

    cursor.close()
    conn.close()

    print("Database successfully loaded")