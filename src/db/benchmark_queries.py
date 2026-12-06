import os
import time
import pandas as pd

from src.db.load_data import connect
from src.config import result

conn = connect()
cursor = conn.cursor()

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

cursor.close()
conn.close()
