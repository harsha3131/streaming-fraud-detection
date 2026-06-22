"""Stateful streaming feature engine.

One transaction in, one feature vector out — with all state (per-user rolling
windows, running spend statistics, seen devices/geos/merchants) maintained
incrementally so the exact same code runs in:

  * offline training      (replay the historical stream chronologically)
  * a Kafka consumer      (score events as they arrive)
  * Spark Structured Streaming (inside applyInPandasWithState per user key)

State is updated *after* feature extraction, so there is no label or
future-information leakage: every feature describes the world as it looked
the instant before the transaction happened.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime, timezone

SHORT_WINDOW = 3600        # 1 hour
LONG_WINDOW = 86400        # 24 hours
NEUTRAL_GAP = 86400.0      # prior for "time since last txn" on a user's first event
MIN_N_FOR_Z = 5            # don't trust a z-score until we've seen a few txns

FEATURE_ORDER = [
    "amount",
    "log_amount",
    "amount_zscore",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_24h",
    "time_since_last",
    "is_new_device",
    "is_new_geo",
    "is_new_merchant",
    "hour",
    "is_night",
]


class FeatureEngine:
    """Incremental per-user feature state. Not thread-safe by design —
    partition the stream by user_id (Kafka key / Spark groupBy) instead."""

    def __init__(self) -> None:
        self._window: dict[int, deque] = defaultdict(deque)   # user -> deque[(ts, amount)]
        self._stats: dict[int, dict] = defaultdict(lambda: {"n": 0, "mean": 0.0, "m2": 0.0})
        self._devices: dict[int, set] = defaultdict(set)
        self._geos: dict[int, set] = defaultdict(set)
        self._merchants: dict[int, set] = defaultdict(set)
        self._last_ts: dict[int, float] = {}

    # ------------------------------------------------------------------ API
    def update_and_extract(self, txn: dict) -> dict:
        """Extract features for `txn`, then fold it into state."""
        u = txn["user_id"]
        ts = float(txn["ts"])
        amount = float(txn["amount"])

        feats = self._extract(u, ts, amount, txn)
        self._update(u, ts, amount, txn)
        return feats

    def to_vector(self, feats: dict) -> list[float]:
        return [float(feats[k]) for k in FEATURE_ORDER]

    # ------------------------------------------------------------ internals
    def _extract(self, u: int, ts: float, amount: float, txn: dict) -> dict:
        win = self._window[u]
        while win and ts - win[0][0] > LONG_WINDOW:
            win.popleft()

        count_1h = sum(1 for t, _ in win if ts - t <= SHORT_WINDOW)
        count_24h = len(win)
        sum_24h = sum(a for _, a in win)

        st = self._stats[u]
        if st["n"] >= MIN_N_FOR_Z:
            std = math.sqrt(st["m2"] / st["n"])
            z = (amount - st["mean"]) / std if std > 1e-9 else 0.0
        else:
            z = 0.0

        last = self._last_ts.get(u)
        gap = (ts - last) if last is not None else NEUTRAL_GAP

        hour = datetime.fromtimestamp(ts, tz=timezone.utc).hour

        return {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "amount_zscore": z,
            "txn_count_1h": count_1h,
            "txn_count_24h": count_24h,
            "amount_sum_24h": sum_24h,
            "time_since_last": gap,
            "is_new_device": 0 if txn["device_id"] in self._devices[u] else 1,
            "is_new_geo": 0 if txn["geo"] in self._geos[u] else 1,
            "is_new_merchant": 0 if txn["merchant_cat"] in self._merchants[u] else 1,
            "hour": hour,
            "is_night": 1 if 1 <= hour <= 5 else 0,
        }

    def _update(self, u: int, ts: float, amount: float, txn: dict) -> None:
        self._window[u].append((ts, amount))
        self._last_ts[u] = ts

        st = self._stats[u]
        st["n"] += 1
        delta = amount - st["mean"]
        st["mean"] += delta / st["n"]
        st["m2"] += delta * (amount - st["mean"])  # Welford's online variance

        self._devices[u].add(txn["device_id"])
        self._geos[u].add(txn["geo"])
        self._merchants[u].add(txn["merchant_cat"])
