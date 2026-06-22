"""Unit tests for the streaming feature engine — run with pytest or directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FeatureEngine


def make_txn(user=1, ts=1000.0, amount=50.0, device=111, geo=5, cat="grocery"):
    return {"user_id": user, "ts": ts, "amount": amount,
            "device_id": device, "geo": geo, "merchant_cat": cat}


def test_first_txn_has_neutral_history():
    f = FeatureEngine().update_and_extract(make_txn())
    assert f["txn_count_1h"] == 0 and f["txn_count_24h"] == 0
    assert f["amount_zscore"] == 0.0            # no stats yet -> no z
    assert f["is_new_device"] == 1 and f["is_new_geo"] == 1
    assert f["time_since_last"] == 86400.0      # neutral prior, not 0


def test_velocity_counts_rise_with_rapid_txns():
    eng = FeatureEngine()
    for i in range(5):
        f = eng.update_and_extract(make_txn(ts=1000.0 + i * 60))
    assert f["txn_count_1h"] == 4 and f["txn_count_24h"] == 4


def test_window_eviction_after_24h():
    eng = FeatureEngine()
    eng.update_and_extract(make_txn(ts=0.0))
    f = eng.update_and_extract(make_txn(ts=90000.0))   # > 24h later
    assert f["txn_count_24h"] == 0


def test_no_leakage_state_updates_after_extraction():
    eng = FeatureEngine()
    f1 = eng.update_and_extract(make_txn(device=999))
    f2 = eng.update_and_extract(make_txn(device=999, ts=1100.0))
    assert f1["is_new_device"] == 1 and f2["is_new_device"] == 0


def test_zscore_flags_amount_spike():
    eng = FeatureEngine()
    for i in range(10):
        eng.update_and_extract(make_txn(ts=1000.0 + i * 3600, amount=50.0 + i % 3))
    f = eng.update_and_extract(make_txn(ts=50000.0, amount=600.0))
    assert f["amount_zscore"] > 5


if __name__ == "__main__":
    import sys, inspect
    mod = sys.modules[__name__]
    fns = [v for k, v in vars(mod).items() if k.startswith("test_") and inspect.isfunction(v)]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
