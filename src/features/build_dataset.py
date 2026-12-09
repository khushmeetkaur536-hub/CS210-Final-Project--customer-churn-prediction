import os
import pandas as pd

from src.config import processed
from src.db.load_data import connect

conn = connect()
cursor = conn.cursor()

for name in ["business", "customer"]:

    cursor.execute(f"""
        SELECT *
        FROM {name}_features
        ORDER BY customer_id
    """)

    rows = cursor.fetchall()

    columns = [
        description.name
        for description in cursor.description
    ]

    df = pd.DataFrame(rows, columns=columns)

    assert df["customer_id"].is_unique
    assert df["churn"].isin([0, 1]).all()

    df.to_csv(
        os.path.join(processed, f"{name}_joined.csv"),
        index=False
    )

    print("Dataset:", name)
    print("Joined shape:", df.shape)
    print(df.head())

cursor.close()
conn.close()

print("Both joined datasets exported")