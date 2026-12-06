"""KnowledgeLens CLI: semantic search + RAG over the CSAI302 Lab 02-08 guides.

Example:
  python main.py "What does a tombstone do in an LSM tree?" --method hnsw --k 5 --diagnose
"""
import argparse

from corpus import load_documents
from rag import RAGPipeline, format_result


def build_parser():
    p = argparse.ArgumentParser(description="KnowledgeLens - semantic document search with RAG")
    p.add_argument("question", help="natural-language question")
    p.add_argument("--repo", default="csai302-course", help="path to the cloned course repo")
    p.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=100, help="words per chunk")
    p.add_argument("--overlap", type=int, default=20, help="overlapping words")
    p.add_argument("--min-score", type=float, default=0.15, help="evidence rule: min cosine similarity")
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="evidence rule: min fraction of question terms covered by the answer sentences")
    p.add_argument("--M", type=int, default=8, help="HNSW neighbours per layer")
    p.add_argument("--ef", type=int, default=50, help="HNSW search beam width")
    p.add_argument("--debug-prompt", action="store_true", help="print the full prompt")
    p.add_argument("--diagnose", action="store_true", help="query inspection mode")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    pipe = RAGPipeline(load_documents(a.repo), a.chunk_size, a.overlap, M=a.M, ef=a.ef)
    res = pipe.answer(a.question, k=a.k, method=a.method,
                      min_score=a.min_score, min_coverage=a.min_coverage)
    print(format_result(res, diagnose=a.diagnose, show_prompt=a.debug_prompt))


if __name__ == "__main__":
    main()
