import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/churn.db")
RAW_TABLE = "telco_raw"
CLEAN_TABLE = "telco_clean"

def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {RAW_TABLE}", conn)

    # remove duplicates
    df = df.drop_duplicates()

    # convert numeric columns safely
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")

    # TotalCharges sometimes has blanks -> becomes NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # fill missing TotalCharges with MonthlyCharges * tenure (simple, beginner-safe)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    # target: Yes/No -> 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # SeniorCitizen should be 0/1 integer
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    # drop rows where churn is missing (safety)
    df = df.dropna(subset=["Churn"])

    df.to_sql(CLEAN_TABLE, conn, if_exists="replace", index=False)
    conn.close()

    print("✅ Clean data saved to table:", CLEAN_TABLE)
    print(df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].head())

if __name__ == "__main__":
    main()