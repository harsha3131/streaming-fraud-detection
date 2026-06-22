"""Train the fraud model on the replayed transaction stream.

Pipeline:
  1. Load (or generate) the synthetic transaction CSV.
  2. Replay it chronologically through the same FeatureEngine the
     streaming consumer uses — no leakage, identical features online/offline.
  3. Temporal train/test split (first 80% of time vs last 20%).
  4. Train XGBoost if installed, otherwise sklearn HistGradientBoosting.
  5. Report AUC-ROC, PR-AUC, recall at a fixed 0.5% false-positive rate,
     and a single-event scoring latency benchmark (p50/p95/p99).
  6. Write metrics + plots + model to artifacts/.

Run:  python -m src.train            (or: python src/train.py)
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

try:  # prefer the resume stack; degrade gracefully so the repo runs anywhere
    from xgboost import XGBClassifier

    MODEL_NAME = "XGBClassifier"
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier

    XGBClassifier = None
    MODEL_NAME = "HistGradientBoostingClassifier (xgboost not installed)"

try:
    from .features import FEATURE_ORDER, FeatureEngine
    from .generate_transactions import generate
except ImportError:  # allow `python src/train.py`
    from features import FEATURE_ORDER, FeatureEngine
    from generate_transactions import generate

DATA_PATH = Path("data/transactions.csv")
ARTIFACTS = Path("artifacts")


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Replay the stream in time order through the streaming feature engine."""
    engine = FeatureEngine()
    X = np.empty((len(df), len(FEATURE_ORDER)), dtype=np.float64)
    records = df.to_dict("records")
    for i, txn in enumerate(records):
        X[i] = engine.to_vector(engine.update_and_extract(txn))
    return X, df["is_fraud"].to_numpy()


def make_model():
    if XGBClassifier is not None:
        return XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="aucpr",
            scale_pos_weight=30,
            n_jobs=-1,
            random_state=42,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_depth=6, class_weight={0: 1, 1: 30}, random_state=42
    )


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.005) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    mask = fpr <= max_fpr
    return float(tpr[mask].max()) if mask.any() else 0.0


def latency_benchmark(model, df: pd.DataFrame, n_events: int = 2000) -> dict:
    """End-to-end single-event scoring: feature extraction + model inference."""
    engine = FeatureEngine()
    sample = df.head(n_events).to_dict("records")
    timings = []
    for txn in sample:
        t0 = time.perf_counter()
        vec = np.asarray([engine.to_vector(engine.update_and_extract(txn))])
        model.predict_proba(vec)
        timings.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings)
    return {
        "events": n_events,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"loaded {len(df):,} transactions from {DATA_PATH}")
    else:
        print("no data file found — generating synthetic stream (seed=42)")
        df = generate()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    X, y = build_features(df)

    split = int(len(df) * 0.8)  # temporal split: train on the past, test on the future
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"train: {len(X_train):,} txns ({y_train.mean():.3%} fraud) | "
          f"test: {len(X_test):,} txns ({y_test.mean():.3%} fraud)")

    model = make_model()
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": MODEL_NAME,
        "features": FEATURE_ORDER,
        "n_transactions": int(len(df)),
        "test_fraud_rate": round(float(y_test.mean()), 5),
        "auc_roc": round(float(roc_auc_score(y_test, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_test, scores)), 4),
        "recall_at_0.5pct_fpr": round(recall_at_fpr(y_test, scores), 4),
        "latency": latency_benchmark(model, df),
        "data": "synthetic (see src/generate_transactions.py, seed=42)",
        "python": platform.python_version(),
    }

    # ---- plots --------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, scores)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color="#F5B841", label=f"AUC = {metrics['auc_roc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC — fraud detection (synthetic test split)")
    plt.legend(); plt.tight_layout()
    plt.savefig(ARTIFACTS / "roc_curve.png", dpi=140); plt.close()

    prec, rec, _ = precision_recall_curve(y_test, scores)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, color="#5EC8D8", label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision–Recall (synthetic test split)")
    plt.legend(); plt.tight_layout()
    plt.savefig(ARTIFACTS / "pr_curve.png", dpi=140); plt.close()

    with open(ARTIFACTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    import pickle

    with open(ARTIFACTS / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    print(json.dumps(metrics, indent=2))
    print(f"\nartifacts written to {ARTIFACTS}/ (metrics.json, roc_curve.png, pr_curve.png, model.pkl)")


if __name__ == "__main__":
    main()
