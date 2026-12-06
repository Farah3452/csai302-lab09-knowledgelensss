"""Executable tests (run: python -m pytest -q  or  python test_search.py)."""
import numpy as np

from chunking import chunk_documents
from exact_search import cosine_similarity, exact_knn
from hnsw import HNSW
from rag import RAGPipeline, citations_are_valid, INSUFFICIENT

DOCS = [
    ("labs/a.md", "# Storage\n\n## Tombstones\nA delete in an LSM tree writes a tombstone marker that hides older versions "
                  "of the key. Compaction drops tombstones only at the bottom level.\n\n## Buffer\n"
                  "The buffer pool keeps hot pages in memory and evicts cold pages with an LRU policy."),
    ("labs/b.md", "# Recovery\n\n## Redo\nRedo repeats history by replaying every update from the oldest recovery LSN.\n\n"
                  "## Undo\nUndo removes the effects of loser transactions and writes compensation records."),
]


def _unit(n, dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, dim))
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_exact_ranking():
    data = _unit(200, 32, 1)
    q = data[17] * 1.0
    res = exact_knn(data, q, 5)
    assert res[0][0] == 17 and abs(res[0][1] - 1.0) < 1e-9          # itself is the best match
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)                   # ranked best first
    assert len({i for i, _ in res}) == 5                            # distinct
    brute = np.argsort(-(data @ q), kind="stable")[:5].tolist()
    assert [i for i, _ in res] == brute                             # matches an independent argsort
    assert np.allclose(cosine_similarity(data, q), data @ q)


def test_hnsw_results():
    data = _unit(500, 32, 2)
    idx = HNSW(32, M=8, seed=7).build(data)
    assert len(idx.graph[0]) == 500                                 # every vector exists at layer 0
    assert idx.max_level == max(idx.levels) and idx.levels[idx.entry_point] == idx.max_level
    q = _unit(1, 32, 3)[0]
    res = idx.search(q, k=10, ef=100)
    ids = [i for i, _ in res]
    assert len(ids) == len(set(ids)) == 10                          # k distinct results
    assert [s for _, s in res] == sorted((s for _, s in res), reverse=True)
    truth = {i for i, _ in exact_knn(data, q, 10)}
    assert len(truth & set(ids)) >= 8                               # high recall at large ef
    # same seed -> same levels (reproducible construction)
    assert HNSW(32, M=8, seed=7).build(data).levels == idx.levels


def test_chunking():
    chunks = chunk_documents(DOCS, chunk_size=10, overlap=3)
    assert chunks and all(c.text.strip() for c in chunks)           # no empty chunks
    assert len({c.chunk_id for c in chunks}) == len(chunks)         # unique ids
    assert all(len(c.text.split()) <= 10 for c in chunks)
    assert {c.source for c in chunks} == {"labs/a.md", "labs/b.md"}
    assert any(c.heading == "Tombstones" for c in chunks)           # headings preserved
    long = [c for c in chunks if c.heading == "Tombstones"]
    assert len(long) >= 2
    assert long[0].text.split()[-3:] == long[1].text.split()[:3]    # 3-word overlap
    assert chunk_documents([("x.md", "# Only heading\n\n   \n")], 10, 2) == []   # empty -> nothing indexed
    for bad in [(0, 0), (10, 10), (10, -1)]:
        try:
            chunk_documents(DOCS, *bad)
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_citation_validity():
    pipe = RAGPipeline(DOCS, chunk_size=30, overlap=5)
    res = pipe.answer("What does a tombstone do in an LSM tree?", k=3, min_score=0.05, min_coverage=0.3)
    assert not res.abstained
    assert citations_are_valid(res.answer, res.retrieved)
    assert res.citations and all(c.chunk_id in {r.chunk_id for r in res.retrieved} for c in res.citations)
    assert any("tombstone" in c.text.lower() for c in res.citations)
    assert not citations_are_valid("Made-up claim [99].", res.retrieved)    # invented id is rejected
    assert not citations_are_valid("No citation at all.", res.retrieved)


def test_rag_abstention():
    pipe = RAGPipeline(DOCS, chunk_size=30, overlap=5)
    unrelated = pipe.answer("What is the capital of Australia?", k=3)          # no known terms
    assert unrelated.abstained and unrelated.answer == INSUFFICIENT and unrelated.retrieved == []
    empty = pipe.answer("   ", k=3)
    assert empty.abstained and "embedding" in empty.reason
    strict = pipe.answer("What does a tombstone do in an LSM tree?", k=3, min_score=0.99)
    assert strict.abstained and "min_score" in strict.reason                   # threshold rule
    assert strict.answer == INSUFFICIENT and not strict.citations


def test_rag_methods_agree_on_small_index():
    pipe = RAGPipeline(DOCS, chunk_size=30, overlap=5, ef=50)
    a, _ = pipe.retrieve("redo replays updates", k=2, method="exact")
    b, _ = pipe.retrieve("redo replays updates", k=2, method="hnsw")
    assert [r.chunk_id for r in a] == [r.chunk_id for r in b]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
