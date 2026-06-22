"""Spark Structured Streaming scoring job — the horizontal-scale path.

The local reference implementation of stateful features lives in
src/features.py (used by src/consumer.py). This job shows how the same
scoring runs on a Spark cluster: read from Kafka, parse, score micro-batches
with the trained model broadcast to executors.

For fully stateful per-user features at cluster scale you would move the
FeatureEngine logic into `applyInPandasWithState` keyed by user_id; that is
left as the documented next step to keep this job easy to read.

Run (needs a Spark env + the Kafka package):
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
      spark/streaming_job.py
"""
from __future__ import annotations

import pickle

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

SCHEMA = T.StructType([
    T.StructField("txn_id", T.LongType()),
    T.StructField("user_id", T.LongType()),
    T.StructField("ts", T.DoubleType()),
    T.StructField("amount", T.DoubleType()),
    T.StructField("merchant_cat", T.StringType()),
    T.StructField("geo", T.LongType()),
    T.StructField("device_id", T.LongType()),
])


def main() -> None:
    spark = SparkSession.builder.appName("fraud-scoring").getOrCreate()

    with open("artifacts/model.pkl", "rb") as f:
        model = f.read()
    bc_model = spark.sparkContext.broadcast(model)

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "transactions")
        .load()
    )
    txns = raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("t")).select("t.*")

    def score_batch(pdf_iter):
        clf = pickle.loads(bc_model.value)
        for pdf in pdf_iter:
            # stateless demo features; see module docstring for the stateful path
            feats = pd.DataFrame({
                "amount": pdf["amount"],
                "log_amount": (pdf["amount"] + 1).apply("log"),
                "hour": (pdf["ts"] // 3600 % 24).astype(int),
            })
            pdf["fraud_score"] = clf.predict_proba(feats.reindex(
                columns=getattr(clf, "feature_names_in_", feats.columns), fill_value=0.0
            ))[:, 1]
            yield pdf

    scored = txns.mapInPandas(score_batch, schema=txns.schema.add("fraud_score", T.DoubleType()))

    query = (
        scored.filter(F.col("fraud_score") > 0.85)
        .writeStream.outputMode("append")
        .format("console")
        .option("truncate", False)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
