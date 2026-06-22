"""Synthetic transaction stream generator with injected fraud patterns.

Produces a chronologically ordered stream of card transactions for ~N users
over a 45-day window, with three injected fraud modes:

  * burst          — rapid-fire sequence of mid/high transactions (velocity attack)
  * spike          — single very large purchase, often at night, new merchant
  * account_takeover — new device + new geo followed by several elevated charges

The point is not to be a perfect simulator — it's to give the feature
engineering and model something with learnable structure so the whole
pipeline can be run, tested, and benchmarked end to end without any
proprietary data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MERCHANT_CATS = ["grocery", "fuel", "dining", "retail", "travel", "electronics", "pharmacy", "utilities"]
SECONDS = {"minute": 60, "hour": 3600, "day": 86400}


def generate(
    n_users: int = 2000,
    days: int = 45,
    legit_txns_per_user: float = 30.0,
    fraud_user_frac: float = 0.06,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    horizon = days * SECONDS["day"]

    # --- user profiles -----------------------------------------------------
    spend_mu = rng.normal(3.6, 0.5, n_users)          # log-amount center per user
    spend_sigma = rng.uniform(0.35, 0.7, n_users)
    home_geo = rng.integers(0, 50, n_users)
    main_device = rng.integers(10_000, 99_999, n_users)
    fav_cats = [rng.choice(len(MERCHANT_CATS), size=3, replace=False) for _ in range(n_users)]

    rows = []

    # --- legitimate traffic -------------------------------------------------
    for u in range(n_users):
        n = max(3, rng.poisson(legit_txns_per_user))
        ts = np.sort(rng.uniform(0, horizon, n))
        # daytime bias: shift each txn toward 8h–22h local
        hour_offset = rng.normal(15, 4, n) % 24
        ts = (ts // SECONDS["day"]) * SECONDS["day"] + hour_offset * SECONDS["hour"]
        amounts = rng.lognormal(spend_mu[u], spend_sigma[u], n)
        for i in range(n):
            cat = int(rng.choice(fav_cats[u])) if rng.random() < 0.8 else int(rng.integers(0, len(MERCHANT_CATS)))
            geo = int(home_geo[u]) if rng.random() < 0.95 else int(rng.integers(0, 50))
            device = int(main_device[u]) if rng.random() < 0.93 else int(rng.integers(10_000, 99_999))
            rows.append((u, float(ts[i]), round(float(amounts[i]), 2), MERCHANT_CATS[cat], geo, device, 0, "legit"))

    # --- fraud injection ----------------------------------------------------
    fraud_users = rng.choice(n_users, size=int(n_users * fraud_user_frac), replace=False)
    for u in fraud_users:
        mode = rng.choice(["burst", "spike", "account_takeover"], p=[0.4, 0.3, 0.3])
        t0 = rng.uniform(5 * SECONDS["day"], horizon)  # let history accumulate first
        user_mean = float(np.exp(spend_mu[u] + spend_sigma[u] ** 2 / 2))

        if mode == "burst":
            k = int(rng.integers(3, 8))
            device = int(rng.integers(10_000, 99_999))
            t = t0
            for _ in range(k):
                t += rng.uniform(10, 120)
                amt = user_mean * rng.uniform(1.5, 4.0)
                rows.append((u, t, round(amt, 2), str(rng.choice(MERCHANT_CATS)), int(home_geo[u]), device, 1, mode))

        elif mode == "spike":
            night = (rng.uniform(1, 5) * SECONDS["hour"]) + (t0 // SECONDS["day"]) * SECONDS["day"]
            amt = user_mean * rng.uniform(6, 15)
            rows.append((u, night, round(amt, 2), "electronics", int(home_geo[u]), int(main_device[u]), 1, mode))

        else:  # account_takeover
            device = int(rng.integers(10_000, 99_999))
            geo = int((home_geo[u] + rng.integers(10, 40)) % 50)
            t = t0
            for _ in range(int(rng.integers(2, 5))):
                t += rng.uniform(300, 3600)
                amt = user_mean * rng.uniform(2.0, 6.0)
                rows.append((u, t, round(amt, 2), str(rng.choice(MERCHANT_CATS)), geo, device, 1, mode))

    df = pd.DataFrame(rows, columns=["user_id", "ts", "amount", "merchant_cat", "geo", "device_id", "is_fraud", "pattern"])
    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(len(df)))
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/transactions.csv")
    p.add_argument("--users", type=int, default=2000)
    p.add_argument("--days", type=int, default=45)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = generate(n_users=args.users, days=args.days, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    fraud_rate = df["is_fraud"].mean()
    print(f"wrote {len(df):,} transactions for {args.users:,} users -> {args.out}")
    print(f"fraud rate: {fraud_rate:.3%} ({int(df['is_fraud'].sum()):,} fraudulent)")


if __name__ == "__main__":
    main()
