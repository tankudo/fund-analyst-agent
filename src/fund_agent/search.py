"""Semantic search over embedded chunks: the question gets the same embedding, chunks are ranked by cosine similarity.

The index is small (hundreds of chunks), so it is loaded into memory as a NumPy matrix. At millions of chunks
this would move to a vector database or an approximate nearest-neighbour index.

Run:  python -m fund_agent.search "What are the ongoing charges?" --strategy section
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fund_agent.embeddings import DEFAULT_MODEL, load_encoder


@dataclass
class Hit:
    score: float
    doc_id: str
    section: str
    chunk_id: str
    text: str


class Index:
    def __init__(self, chunks: pd.DataFrame, model_name: str):
        models = set(chunks["model"]) if "model" in chunks else {model_name}
        if models != {model_name}:
            raise ValueError(f"index was built with {models}, not {model_name}: vectors would not be comparable")
        self.chunks = chunks.reset_index(drop=True)
        self.matrix = np.vstack(self.chunks["embedding"].to_numpy()).astype(np.float32)
        self.encoder = load_encoder(model_name)

    @classmethod
    def from_parquet(cls, path: str, strategy: str, model_name: str = DEFAULT_MODEL) -> Index:
        df = pd.read_parquet(path, filters=[("strategy", "==", strategy)])
        return cls(df, model_name)

    def search(self, question: str, k: int = 5, doc_id: str | None = None) -> list[Hit]:
        q = self.encoder.encode([question])[0]
        scores = self.matrix @ q                         # vectors are normalised: dot product = cosine similarity
        if doc_id is not None:
            scores = np.where(self.chunks["doc_id"].to_numpy() == doc_id, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [Hit(float(scores[i]), *self.chunks.loc[i, ["doc_id", "section", "chunk_id", "text"]])
                for i in top if np.isfinite(scores[i])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--index", default="data/processed/embeddings")
    ap.add_argument("--strategy", default="section", choices=["fixed", "section"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args(argv)
    for h in Index.from_parquet(a.index, a.strategy, a.model).search(a.question, a.k):
        print(f"{h.score:.3f}  {h.doc_id}  [{h.section}]\n       {h.text[:160]}\n")


if __name__ == "__main__":
    main()
