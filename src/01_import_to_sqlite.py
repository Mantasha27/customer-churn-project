import sqlite3
import pandas as pd
from pathlib import Path

CSV_PATH = Path("data/telco_customer_churn.csv")
DB_PATH = Path("data/churn.db")
TABLE_NAME = "telco_raw"

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found at: {CSV_PATH.resolve()}")

    df = pd.read_csv(CSV_PATH)

    conn = sqlite3.connect(DB_PATH)
    df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    conn.close()

    print("✅ Imported CSV into SQLite")
    print("DB:", DB_PATH)
    print("Table:", TABLE_NAME)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

if __name__ == "__main__":
    main()