import sqlite3
import pandas as pd
from pathlib import Path
import joblib

DB_PATH = Path("data/churn.db")
FEATURES_TABLE = "telco_features"
PRED_TABLE = "churn_predictions"

MODEL_PATH = Path("outputs/model.joblib")
EXPORT_PATH = Path("outputs/churn_predictions.csv")

def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {FEATURES_TABLE}", conn)

    clf = joblib.load(MODEL_PATH)

    X = df.drop(columns=["Churn"])

    proba = clf.predict_proba(X)[:, 1]
    pred = (proba >= 0.7).astype(int)

    out = df.copy()
    out["churn_probability"] = proba
    out["churn_prediction"] = pred

    # save back to sqlite
    out.to_sql(PRED_TABLE, conn, if_exists="replace", index=False)
    conn.close()

    # export csv for tableau
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(EXPORT_PATH, index=False)

    print("✅ Saved predictions to SQLite table:", PRED_TABLE)
    print("✅ Exported CSV for Tableau:", EXPORT_PATH)

if __name__ == "__main__":
    main()