"""Replay the synthetic transaction stream into Kafka.

Usage:
    docker compose up -d            # start a local Kafka broker
    python -m src.producer --speedup 600
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

try:
    from kafka import KafkaProducer
except ImportError as e:  # pragma: no cover
    raise SystemExit("kafka-python not installed — `pip install kafka-python`") from e

TOPIC = "transactions"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/transactions.csv")
    p.add_argument("--bootstrap", default="localhost:9092")
    p.add_argument("--speedup", type=float, default=600.0, help="replay N× faster than real time")
    args = p.parse_args()

    df = pd.read_csv(args.data)
    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        key_serializer=lambda k: str(k).encode(),          # key by user -> per-user ordering
        value_serializer=lambda v: json.dumps(v).encode(),
    )

    prev_ts = None
    for txn in df.to_dict("records"):
        if prev_ts is not None:
            time.sleep(max(0.0, (txn["ts"] - prev_ts) / args.speedup))
        prev_ts = txn["ts"]
        producer.send(TOPIC, key=txn["user_id"], value=txn)
    producer.flush()
    print(f"replayed {len(df):,} transactions to topic '{TOPIC}'")


if __name__ == "__main__":
    main()
