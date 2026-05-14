import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/churn.db")
CLEAN_TABLE = "telco_clean"
FEATURES_TABLE = "telco_features"

def tenure_group(t):
    if t <= 12:
        return "0-12"
    elif t <= 24:
        return "13-24"
    elif t <= 48:
        return "25-48"
    return "49+"

def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {CLEAN_TABLE}", conn)

    # tenure group
    df["tenure_group"] = df["tenure"].apply(tenure_group)

    # average monthly spend
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # simplify categories
    service_cols = [
        "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    for col in service_cols:
        df[col] = df[col].replace({"No phone service": "No", "No internet service": "No"})

    df.to_sql(FEATURES_TABLE, conn, if_exists="replace", index=False)
    conn.close()

    print("✅ Feature table saved to:", FEATURES_TABLE)
    print(df[["tenure", "tenure_group", "avg_monthly_spend"]].head())

if __name__ == "__main__":
    main()