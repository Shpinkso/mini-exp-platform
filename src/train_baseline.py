from __future__ import annotations

import time

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_NAME, MODELS_DIR
from .dataset_wine import WineData


def main():
    data = WineData()
    df = data.load()
    X, y = data.split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, n_jobs=None)),
        ]
    )

    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    model_path = MODELS_DIR / f"{MODEL_NAME}.joblib"
    joblib.dump(
        {
            "model": pipe,
            "feature_columns": list(X.columns),
            "metadata": {
                "target": "label",
                "created_at": pd.Timestamp.utcnow().isoformat(),
                "train_time_sec": round(train_time, 3),
                "metrics": {"accuracy": acc, "roc_auc": auc},
            },
        },
        model_path,
    )

    # Write/append model card
    card = MODELS_DIR / "model_card.md"
    card.write_text(
        f"""
    # Model Card — {MODEL_NAME}

    - **Task**: Binary classification (wine quality >= 6)
    - **Model**: LogisticRegression (with StandardScaler)
    - **Metrics (hold‑out)**: accuracy={acc:.4f}, roc_auc={auc:.4f}
    - **Created**: {pd.Timestamp.utcnow().isoformat()}Z
    - **Train time**: {train_time:.2f}s
    - **Features**: {', '.join(X.columns)}
    """
    )

    print(f"Saved model → {model_path}")
    print(f"Accuracy={acc:.4f} ROC_AUC={auc:.4f}")


if __name__ == "__main__":
    main()
