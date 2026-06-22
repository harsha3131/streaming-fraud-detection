"""Generate an Evidently data-drift report between two windows of traffic.

Simulates production drift by inflating amounts in the "current" window,
then renders an HTML report — the same mechanism you'd wire to an automated
retraining trigger.

Requires:  pip install "evidently==0.4.40"
Usage:     python -m src.drift_report   ->  artifacts/drift_report.html
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report
except ImportError as e:  # pragma: no cover
    raise SystemExit('evidently not installed — `pip install "evidently==0.4.40"`') from e

from .features import FEATURE_ORDER, FeatureEngine


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    engine = FeatureEngine()
    rows = [engine.to_vector(engine.update_and_extract(t)) for t in df.to_dict("records")]
    return pd.DataFrame(rows, columns=FEATURE_ORDER)


def main() -> None:
    df = pd.read_csv("data/transactions.csv")
    split = int(len(df) * 0.5)
    reference = featurize(df.iloc[:split])

    drifted = df.iloc[split:].copy()
    drifted["amount"] = drifted["amount"] * np.random.default_rng(7).uniform(1.3, 1.8, len(drifted))
    current = featurize(drifted)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    out = Path("artifacts/drift_report.html")
    out.parent.mkdir(exist_ok=True)
    report.save_html(str(out))
    print(f"drift report -> {out}")


if __name__ == "__main__":
    main()
