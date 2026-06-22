"""Score transactions from Kafka in real time.

Loads the trained model, maintains streaming feature state with the same
FeatureEngine used at training time, and prints an alert for every event
whose fraud score crosses the threshold.

Usage:
    python -m src.consumer --threshold 0.85
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

try:
    from kafka import KafkaConsumer
except ImportError as e:  # pragma: no cover
    raise SystemExit("kafka-python not installed — `pip install kafka-python`") from e

from .features import FeatureEngine

TOPIC = "transactions"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", default="localhost:9092")
    p.add_argument("--model", default="artifacts/model.pkl")
    p.add_argument("--threshold", type=float, default=0.85)
    args = p.parse_args()

    with open(args.model, "rb") as f:
        model = pickle.load(f)
    engine = FeatureEngine()

    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=args.bootstrap,
        value_deserializer=lambda b: json.loads(b.decode()),
        auto_offset_reset="earliest",
    )
    print(f"listening on '{TOPIC}' (threshold={args.threshold}) — Ctrl-C to stop")

    seen = alerts = 0
    for msg in consumer:
        txn = msg.value
        vec = np.asarray([engine.to_vector(engine.update_and_extract(txn))])
        score = float(model.predict_proba(vec)[0, 1])
        seen += 1
        if score >= args.threshold:
            alerts += 1
            print(f"ALERT  score={score:.3f}  user={txn['user_id']}  "
                  f"amount=${txn['amount']:.2f}  cat={txn['merchant_cat']}  "
                  f"({alerts} alerts / {seen} events)")


if __name__ == "__main__":
    main()
