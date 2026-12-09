"""Embeddings for chunks, computed inside Spark.

Two encoders:
- "sentence-transformers/...": a real model (default all-MiniLM-L6-v2, 384 dimensions, runs on CPU);
- "hash": a deterministic bag-of-words hashing encoder with no download. Used in tests and CI,
  and as an offline fallback. It matches shared words, not meaning, so it is only a baseline.

Run:  python -m fund_agent.embeddings --input data/processed/chunks --output data/processed/embeddings
"""
from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Iterator

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from fund_agent.spark import get_spark

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HASH_DIM = 256


class HashEncoder:
    """Words are hashed into HASH_DIM buckets; the vector is L2-normalised so a dot product is cosine similarity."""

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9%.]+", (t or "").lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class SentenceEncoder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # imported here: heavy, and not needed in CI
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


def load_encoder(model_name: str):
    return HashEncoder() if model_name == "hash" else SentenceEncoder(model_name)


def add_embeddings(chunks: DataFrame, model_name: str = DEFAULT_MODEL, batch_size: int = 64) -> DataFrame:
    """Adds an `embedding` column (array<float>).

    Iterator pandas UDF: Spark sends Arrow batches of a partition (up to
    spark.sql.execution.arrow.maxRecordsPerBatch rows, 10,000 by default) through one Python iterator,
    so the model is loaded once per task, not once per batch. The model itself encodes `batch_size` texts
    at a time, which bounds its memory."""

    @F.pandas_udf(T.ArrayType(T.FloatType()))
    def embed(batches: Iterator[pd.Series]) -> Iterator[pd.Series]:
        encoder = load_encoder(model_name)          # once per task
        for texts in batches:
            vectors = encoder.encode(texts.fillna("").tolist(), batch_size=batch_size)
            yield pd.Series(list(vectors))

    return chunks.withColumn("embedding", embed("text")).withColumn("model", F.lit(model_name))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/processed/chunks")
    ap.add_argument("--output", default="data/processed/embeddings")
    ap.add_argument("--model", default=DEFAULT_MODEL, help='model name, or "hash" for the offline baseline')
    a = ap.parse_args(argv)
    spark = get_spark("embeddings")
    out = add_embeddings(spark.read.parquet(a.input), a.model).cache()
    out.write.mode("overwrite").partitionBy("strategy").parquet(a.output)
    out.groupBy("strategy").agg(F.count("*").alias("chunks"), F.first(F.size("embedding")).alias("dimensions")).show()
    spark.stop()


if __name__ == "__main__":
    main()
