import os
import time
import pandas as pd

from src.db.load_data import connect
from src.config import result

conn = connect()
cursor = conn.cursor()

results = []

for name in ["business", "customer"]:

    index_name = f"idx_{name}_age"

    query = f"""
        SELECT *
        FROM {name}_customers
        WHERE age = 25
    """

    cursor.execute(
        f"DROP INDEX IF EXISTS {index_name}"
    )

    cursor.execute(
        f"ANALYZE {name}_customers"
    )

    cursor.execute(query)
    cursor.fetchall()

    for i in range(10):

        start = time.perf_counter()

        cursor.execute(query)
        cursor.fetchall()

        end = time.perf_counter()

        results.append({
            "dataset": name,
            "indexed": False,
            "time_ms": (end - start) * 1000
        })
    
    cursor.execute(f"""
        CREATE INDEX {index_name}
        ON {name}_customers(age)
    """)

    legacy = {
    "business": "ind3x_business_age",
    "customer": "index_customer_age"
    }

    cursor.execute(
        f"DROP INDEX IF EXISTS {legacy[name]}"
    )

    cursor.execute(
        f"ANALYZE {name}_customers"
    )

    cursor.execute(query)
    cursor.fetchall()

    for i in range(10):

        start = time.perf_counter()

        cursor.execute(query)
        cursor.fetchall()

        end = time.perf_counter()

        results.append({
            "dataset": name,
            "indexed": True,
            "time_ms": (end - start) * 1000
        })

    conn.commit()

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(result, "metrics", "sql_benchmark.csv"),
    index=False
)

summary = results_df.groupby(
    ["dataset", "indexed"]
)["time_ms"].mean()

print(summary)

view_results = []

for name, group, contract, support in [
    ("business", "customer_segment",
     "contract_type", "support_tickets"),

    ("customer", "subscription_type",
     "contract_length", "support_calls")
]:

    queries = {
        "live": f"""
            SELECT
                {group},
                {contract},
                COUNT(*) AS customers,
                AVG(churn::numeric) AS churn_rate,
                AVG({support}) AS avg_support
            FROM {name}_features
            GROUP BY {group}, {contract}
        """,

        "materialized": f"""
            SELECT *
            FROM {name}_segment_summary
        """
    }

    for mode, sql in queries.items():

        cursor.execute(sql)
        cursor.fetchall()

        for i in range(10):

            start = time.perf_counter()

            cursor.execute(sql)
            cursor.fetchall()

            end = time.perf_counter()

            view_results.append({
                "dataset": name,
                "mode": mode,
                "time_ms": (end - start) * 1000
            })

view_results_df = pd.DataFrame(view_results)

view_results_df.to_csv(
    os.path.join(
        result, "metrics", "materialized_benchmark.csv"
    ),
    index=False
)

print(
    view_results_df.groupby(
        ["dataset", "mode"]
    )["time_ms"].mean()
)

cursor.close()
conn.close()

cursor.close()
conn.close()
