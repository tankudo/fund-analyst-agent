import numpy as np
import pandas as pd
import pytest

from fund_agent.embeddings import HashEncoder, add_embeddings
from fund_agent.search import Index


def test_hash_encoder_is_normalised_and_deterministic():
    enc = HashEncoder()
    a, b = enc.encode(["Ongoing charges 0.20%", "Ongoing charges 0.20%"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0)
    assert np.allclose(enc.encode([""])[0], 0)


def test_spark_adds_embedding_per_chunk(spark):
    chunks = spark.createDataFrame(
        [("a.pdf", "section", "a.pdf::section::0", "Charges", "Charges: ongoing charges 0.20%"),
         ("b.pdf", "section", "b.pdf::section::0", "Key risks", "Key risks: equity markets can fall")],
        ["doc_id", "strategy", "chunk_id", "section", "text"])
    rows = add_embeddings(chunks, "hash").collect()
    assert len(rows) == 2 and all(len(r.embedding) == 256 and r.model == "hash" for r in rows)


def make_index():
    texts = ["Charges: ongoing charges 0.20% per year", "Key risks: equity markets can fall",
             "Charges: ongoing charges 0.07% per year"]
    df = pd.DataFrame({"doc_id": ["a.pdf", "a.pdf", "b.pdf"], "section": ["Charges", "Key risks", "Charges"],
                       "chunk_id": ["a0", "a1", "b0"], "text": texts, "model": "hash"})
    df["embedding"] = list(HashEncoder().encode(texts))
    return Index(df, "hash")


def test_search_ranks_matching_chunk_first():
    hits = make_index().search("what are the ongoing charges", k=2)
    assert {h.section for h in hits} == {"Charges"}


def test_search_can_be_limited_to_one_document():
    hits = make_index().search("ongoing charges", k=5, doc_id="b.pdf")
    assert [h.chunk_id for h in hits] == ["b0"]


def test_index_refuses_vectors_of_another_model():
    df = make_index().chunks
    with pytest.raises(ValueError):
        Index(df, "sentence-transformers/all-MiniLM-L6-v2")
