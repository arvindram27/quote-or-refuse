"""Build the offline corpus index and print an ingest report."""

import argparse
import time
from pathlib import Path

from qr.corpus import CorpusEmpty, load_corpus
from qr.index import BM25Index

SAMPLE_QUERIES = (
    "declare a query parameter with a default value",
    "run the development server with uvicorn",
    "dependencies with yield and cleanup",
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    try:
        corpus = load_corpus(args.corpus)
    except CorpusEmpty as exc:
        parser.exit(1, f"Refused: {exc}\n")
    started = time.perf_counter()
    index = BM25Index.build(corpus.chunks)
    build_ms = (time.perf_counter() - started) * 1000.0
    if args.report:
        print(f"pages: {len(corpus.pages)}")
        print(f"chunks: {len(corpus.chunks)}")
        print(f"index_build_ms: {build_ms:.3f}")
        for query in SAMPLE_QUERIES:
            results = index.search(query, k=1)
            page_path = results[0][0].page_path if results else "(no match)"
            print(f"rank1: {page_path} | query: {query}")


if __name__ == "__main__":
    main()
