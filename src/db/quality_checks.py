import os
import pandas as pd

from src.db.load_data import connect
from src.config import processed

conn = conn()

cursor = conn.cursor()

names = ["business", "customer"]

for name in names:
    df = pd.read_csv(os.path.join(processed, f"{name}_clean.csv"),
        dtype={"customer_id": str})

    expected_len = len(df)

    tables = [
        f"{name}_customers",
        f"{name}_behavior",
        f"{name}_outcomes",
        f"{name}_features"
    ]

    for table in tables:
        cursor.execute(f"""
            SELECT
                COUNT(*),
                COUNT(DISTINCT customer_id)
            FROM {table}
        """)
        total_count, unique_count = cursor.fetchone()

        print(table)
        print("Total records:", total_count)
        print("Unique customers:", unique_count)

        assert total_count == expected_len
        assert unique_count == expected_len

        cursor.execute(f"""
        SELECT customer_id, churn
        FROM {name}_outcomes
    """)

    database_outcomes = dict(cursor.fetchall())
    csv_outcomes = dict(zip(df["customer_id"], df["churn"]))

    assert database_outcomes == csv_outcomes
    
cursor.close()
conn.close()

print("All quality checks passed")