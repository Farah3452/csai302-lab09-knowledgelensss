"""RAG evaluation: the five questions in rag_questions.json + k and chunking comparisons."""
import argparse
import json

from corpus import load_documents
from rag import RAGPipeline, citations_are_valid


def run_question(pipe, item, k, method, min_score, min_coverage):
    res = pipe.answer(item["question"], k=k, method=method, min_score=min_score, min_coverage=min_coverage)
    expected = set(item.get("expected_sources", []))
    retrieved_sources = [r.source for r in res.retrieved]
    return {
        "id": item["id"], "type": item["type"], "question": item["question"],
        "expected_sources": sorted(expected), "unsupported": bool(item.get("unsupported")),
        "retrieved": [{"rank": r.rank, "chunk_id": r.chunk_id, "source": r.source,
                       "heading": r.heading, "score": round(r.score, 4)} for r in res.retrieved],
        "expected_source_retrieved": bool(expected & set(retrieved_sources)) if expected else None,
        "abstained": res.abstained, "reason": res.reason, "coverage": round(res.coverage, 3),
        "answer": res.answer,
        "cited_chunks": [f"[{c.rank}] {c.chunk_id} {c.source} §{c.heading}" for c in res.citations],
        "citations_valid": citations_are_valid(res.answer, res.retrieved) if not res.abstained else None,
    }


def show(r):
    print(f"\n{r['id']} ({r['type']}): {r['question']}")
    print(f"  expected: {r['expected_sources'] or 'UNSUPPORTED'}   expected source retrieved: {r['expected_source_retrieved']}")
    for x in r["retrieved"]:
        print(f"  [{x['rank']}] {x['chunk_id']} {x['score']:.3f} {x['source']} §{x['heading']}")
    print(f"  abstained={r['abstained']} coverage={r['coverage']} citations_valid={r['citations_valid']} {r['reason']}")
    print(f"  answer: {r['answer']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="csai302-course")
    ap.add_argument("--questions", default="rag_questions.json")
    ap.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-score", type=float, default=0.15)
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--out", default="rag_eval_results.json")
    a = ap.parse_args()

    docs = load_documents(a.repo)
    items = json.load(open(a.questions, encoding="utf-8"))
    out = {"main": [], "comparison": []}

    print(f"=== Part 1: five questions (chunk 100/20, k={a.k}, method={a.method}) ===")
    pipe = RAGPipeline(docs, 100, 20)
    for item in items:
        r = run_question(pipe, item, a.k, a.method, a.min_score, a.min_coverage)
        out["main"].append(r)
        show(r)

    cmp_item = next(i for i in items if i.get("comparison"))
    print(f"\n=== Part 2: comparison on {cmp_item['id']} (same TF-IDF model, method={a.method}) ===")
    for size, ov in [(100, 20), (200, 40)]:
        p = RAGPipeline(docs, size, ov)
        for k in (2, 5):
            r = run_question(p, cmp_item, k, a.method, a.min_score, a.min_coverage)
            r.update({"chunk_size": size, "overlap": ov, "k": k, "n_chunks": len(p.chunks)})
            out["comparison"].append(r)
            print(f"\nchunk {size}/{ov} ({len(p.chunks)} chunks), k={k}: top scores "
                  f"{[x['score'] for x in r['retrieved']]}")
            print(f"  sources: {[x['source'].split('/')[-2] + '/' + x['source'].split('/')[-1] + '§' + x['heading'] for x in r['retrieved']]}")
            print(f"  abstained={r['abstained']} coverage={r['coverage']}")
            print(f"  answer: {r['answer']}")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved details to {a.out}")


if __name__ == "__main__":
    main()
