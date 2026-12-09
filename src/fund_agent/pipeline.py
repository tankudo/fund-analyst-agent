"""PySpark document pipeline: PDF files -> pages of text -> chunks (two strategies) -> Parquet.

Run:  python -m fund_agent.pipeline --input data/raw --output data/processed/chunks
"""
from __future__ import annotations

import argparse
import io

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

from fund_agent.chunking import STRATEGIES, clean_text
from fund_agent.spark import get_spark

PAGE_SCHEMA = T.ArrayType(T.StructType([
    T.StructField("page", T.IntegerType()),
    T.StructField("text", T.StringType()),
]))
CHUNK_SCHEMA = T.ArrayType(T.StructType([
    T.StructField("chunk_no", T.IntegerType()),
    T.StructField("section", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("n_words", T.IntegerType()),
]))


@F.udf(PAGE_SCHEMA)
def pdf_pages(content: bytearray):
    """Text of every page; an unreadable PDF gives an empty list instead of failing the whole job."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        reader = PdfReader(io.BytesIO(bytes(content)))
        return [(i + 1, clean_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    except (PyPdfError, ValueError, KeyError, OSError):
        return []


def make_chunk_udf(strategy: str):
    fn = STRATEGIES[strategy]

    @F.udf(CHUNK_SCHEMA)
    def chunk(text: str):
        return [(i, c.section, c.text, c.n_words) for i, c in enumerate(fn(text or ""))]
    return chunk


def load_documents(spark: SparkSession, path: str) -> DataFrame:
    """One row per distinct PDF: doc_id (file name), path, binary content.
    The same file downloaded twice ("fund.pdf", "fund (1).pdf") has the same content hash and is kept once,
    so it does not get double weight in search."""
    docs = (spark.read.format("binaryFile").option("pathGlobFilter", "*.pdf").load(path)
            .select(F.element_at(F.split("path", "/"), -1).alias("doc_id"), "path", "content",
                    F.sha2("content", 256).alias("content_hash")))
    first = F.row_number().over(Window.partitionBy("content_hash").orderBy(F.length("doc_id"), "doc_id"))
    return docs.withColumn("_n", first).filter("_n = 1").drop("_n")


def build_chunks(docs: DataFrame, strategies=("fixed", "section")) -> DataFrame:
    """Chunks per document. Sections can run across pages, so pages are joined into one text per
    document before chunking; the first page of each chunk is kept for citations."""
    pages = (docs.select("doc_id", F.explode(pdf_pages("content")).alias("p"))
             .select("doc_id", "p.page", "p.text"))
    full = (pages.groupBy("doc_id")
            .agg(F.array_join(F.transform(F.array_sort(F.collect_list(F.struct("page", "text"))),
                                          lambda x: x["text"]), "\n").alias("text"),
                 F.count("*").alias("n_pages")))
    parts = []
    for s in strategies:
        parts.append(full.select("doc_id", "n_pages", F.lit(s).alias("strategy"),
                                 F.explode(make_chunk_udf(s)("text")).alias("c")))
    return (parts[0].unionByName(*parts[1:]) if len(parts) > 1 else parts[0]).select(
        "doc_id", "n_pages", "strategy", "c.chunk_no", "c.section", "c.text", "c.n_words",
        F.concat_ws("::", "doc_id", "strategy", "c.chunk_no").alias("chunk_id"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/raw")
    ap.add_argument("--output", default="data/processed/chunks")
    a = ap.parse_args(argv)
    spark = get_spark("document-pipeline")
    chunks = build_chunks(load_documents(spark, a.input)).cache()
    chunks.write.mode("overwrite").partitionBy("strategy").parquet(a.output)
    (chunks.groupBy("strategy").agg(F.countDistinct("doc_id").alias("documents"), F.count("*").alias("chunks"),
                                    F.round(F.avg("n_words")).alias("avg_words"),
                                    F.max("n_words").alias("max_words")).show())
    spark.stop()


if __name__ == "__main__":
    main()
