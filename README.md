# Real-Time Fraud Detection with Streaming ML

End-to-end streaming fraud detection: a synthetic transaction generator, a
**stateful streaming feature engine** (identical code online and offline, no
leakage), gradient-boosted scoring, Kafka producer/consumer for live scoring,
an Evidently drift report, and a Spark Structured Streaming job for the
cluster-scale path.

```
generator ──> Kafka topic ──> consumer (FeatureEngine + model) ──> alerts
                  │                                   │
                  └──> Spark Structured Streaming ────┘   (scale path)

offline:  replay stream chronologically ──> train ──> artifacts/
monitor:  Evidently drift report ──> retraining trigger
```

## Why it's built this way

- **One feature implementation, two contexts.** `src/features.py` maintains
  per-user rolling windows, Welford running spend statistics, and seen
  device/geo/merchant sets incrementally. Training *replays* the historical
  stream through the same engine the Kafka consumer uses — so there is no
  online/offline skew and no future-information leakage (state updates only
  *after* extraction; `tests/test_features.py` pins this down).
- **Temporal split, not random.** The model trains on the past and is tested
  on the future, the way fraud models actually face the world.
- **Honest operating-point metric.** Fraud is ~0.7% of traffic, so accuracy is
  meaningless. The eval reports PR-AUC and **recall at a fixed 0.5% false
  positive rate** — the number an ops team actually cares about.

## Quickstart (no Kafka needed)

```bash
pip install -r requirements.txt
python src/generate_transactions.py        # synthetic 60K-txn stream
python src/train.py                        # train + eval + artifacts/
python tests/test_features.py              # unit tests
```

## Live scoring demo (Kafka)

```bash
docker compose up -d
python -m src.producer --speedup 600       # replay the stream into Kafka
python -m src.consumer --threshold 0.85    # real-time alerts (separate shell)
python -m src.drift_report                 # Evidently HTML drift report
```

## Results — synthetic data, reproducible with seed 42

Produced by `python src/train.py` in this repo (60,603 transactions, 2,000
users, 0.66% fraud across burst / spike / account-takeover patterns; temporal
80/20 split; sklearn HistGradientBoosting — XGBoost is used automatically when
installed):

| Metric | Value |
|---|---|
| AUC-ROC | **0.9964** |
| PR-AUC | **0.9046** |
| Recall @ 0.5% FPR | **0.9412** |
| Single-event scoring latency (features + inference) | p50 **0.61 ms** · p99 **0.88 ms** |

![ROC](artifacts/roc_curve.png)

These numbers describe *this synthetic benchmark* — real-world performance
depends entirely on the data. The repo's value is the architecture: leak-free
streaming features, an honest evaluation protocol, and a scoring path fast
enough that the network, not the model, is your latency budget.

## Repo map

```
src/generate_transactions.py   synthetic stream w/ injected fraud patterns
src/features.py                stateful streaming feature engine (core)
src/train.py                   replay -> train -> metrics + plots + model
src/producer.py, consumer.py   Kafka replay + real-time scoring
src/drift_report.py            Evidently data-drift report
spark/streaming_job.py         Spark Structured Streaming scale path
tests/test_features.py         leakage + windowing + velocity tests
```

## Roadmap

- Feast feature store for the online/offline feature registry
- `applyInPandasWithState` port of FeatureEngine for fully stateful Spark
- Threshold auto-tuning from a labeled feedback loop

MIT © Sri Harsha Joshi
