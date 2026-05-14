import sqlite3
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns

DB_PATH = Path("data/churn.db")
FEATURES_TABLE = "telco_features"

MODEL_PATH = Path("outputs/model.joblib")
METRICS_PATH = Path("reports/metrics.txt")
CM_PATH = Path("reports/confusion_matrix.png")

def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {FEATURES_TABLE}", conn)
    conn.close()

    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    # do not use customerID for training
    if "customerID" in X.columns:
        X = X.drop(columns=["customerID"])

    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend"]
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    clf = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    # save model
    joblib.dump(clf, MODEL_PATH)

    # save metrics
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("Telco Customer Churn - Logistic Regression\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F1:        {f1:.4f}\n")
        f.write(f"ROC-AUC:   {auc:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\nConfusion matrix:\n")
        f.write(str(cm))

    # confusion matrix image
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=200)
    plt.close()

    print("✅ Model trained and saved:", MODEL_PATH)
    print("✅ Metrics saved:", METRICS_PATH)
    print("✅ Confusion matrix image saved:", CM_PATH)

if __name__ == "__main__":
    main()
    