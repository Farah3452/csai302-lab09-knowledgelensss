"""Retrieval-augmented generation pipeline (retrieval, prompt, extractive answer, abstention)."""
import re
from dataclasses import dataclass, field

import numpy as np

from chunking import chunk_documents
from embedding import TfidfEmbedder
from exact_search import exact_knn
from hnsw import HNSW

INSUFFICIENT = "INSUFFICIENT EVIDENCE: the course guides do not contain enough support to answer this question."
CITATION_RE = re.compile(r"\[(\d+)\]")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*`])|\n+|\s-\s(?=[A-Z*])|\s\|\s")
BOLD_LABEL_RE = re.compile(r"\*\*([^*]+?)[.:]?\*\*")
MARKUP_RE = re.compile(r"[*`_#>|]+")


@dataclass
class Retrieved:
    rank: int          # 1-based; this is also the citation number [rank]
    chunk_id: str
    source: str
    heading: str
    text: str
    score: float


@dataclass
class RAGResult:
    question: str
    method: str
    k: int
    retrieved: list = field(default_factory=list)
    prompt: str = ""
    answer: str = ""
    citations: list = field(default_factory=list)   # list of Retrieved actually cited
    abstained: bool = False
    reason: str = ""
    coverage: float = 0.0


class RAGPipeline:
    def __init__(self, docs, chunk_size=100, overlap=20, M=8, ef=50, seed=42):
        self.chunk_size, self.overlap, self.M, self.ef = chunk_size, overlap, M, ef
        self.chunks = chunk_documents(docs, chunk_size, overlap)
        if not self.chunks:
            raise ValueError("no chunks could be created from the documents")
        self.embedder = TfidfEmbedder()
        self.matrix = self.embedder.fit_transform([self._embed_text(c) for c in self.chunks])
        self.hnsw = HNSW(self.matrix.shape[1], M=M, seed=seed).build(self.matrix)

    @staticmethod
    def _embed_text(c):
        return f"{c.heading} {c.text}"

    # ---- (b) retrieval and ranking ----
    def retrieve(self, question, k=5, method="exact"):
        q = self.embedder.transform([question])[0]
        if not np.any(q):
            return [], q                    # no usable embedding
        if method == "exact":
            hits = exact_knn(self.matrix, q, k)
        elif method == "hnsw":
            hits = self.hnsw.search(q, k=k, ef=self.ef)
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        out = []
        for rank, (idx, score) in enumerate(hits, 1):
            c = self.chunks[idx]
            out.append(Retrieved(rank, c.chunk_id, c.source, c.heading, c.text, float(score)))
        return out, q

    # ---- (c) context and prompt ----
    @staticmethod
    def build_prompt(question, retrieved):
        ctx = "\n\n".join(f"[{r.rank}] (source: {r.source}, section: {r.heading or 'n/a'})\n{r.text}"
                          for r in retrieved)
        return ("You are a teaching assistant. Answer the question using ONLY the numbered evidence "
                "below. Cite the passages you use as [n]. If the evidence does not contain the "
                "answer, say that there is insufficient evidence.\n\n"
                f"EVIDENCE:\n{ctx}\n\nQUESTION: {question}\n\nANSWER:")

    # ---- (d) offline extractive answer generation ----
    def _extractive_answer(self, question, q_vec, retrieved, max_sentences=3, per_chunk=2):
        cands, seen = [], set()
        q_terms = set(self.embedder.terms(question))
        for r in retrieved:
            text = BOLD_LABEL_RE.sub(r"\1:", r.text)      # "**Label.** body" -> "Label: body"
            for s in SENTENCE_RE.split(text):
                s = re.sub(r"\s+", " ", MARKUP_RE.sub("", s)).strip(" -")
                # skip tiny pieces and fragments cut by a chunk boundary (no capital start / no final punctuation)
                if len(s.split()) < 4 or not (s[0].isupper() or s[0].isdigit()) or s[-1] not in ".!?:)":
                    continue
                if s in seen:
                    continue
                seen.add(s)
                s_terms = self.embedder.terms(s)
                shared = q_terms & set(s_terms)
                if not shared:
                    continue
                # idf^2-weighted overlap: rare (distinctive) question terms dominate; mild length normalisation
                weight = sum(self.embedder.idf(t) ** 2 for t in shared) / (len(s_terms) ** 0.3)
                score = weight * (1.0 + r.score)              # favour sentences from better chunks
                if score > 0:
                    cands.append((score, r.rank, s))
        cands.sort(key=lambda t: (-t[0], t[1]))
        if cands:                                   # drop sentences far weaker than the best one
            cands = [c for c in cands if c[0] >= 0.4 * cands[0][0]]
        chosen, used = [], {}
        for score, rank, s in cands:
            if len(chosen) >= max_sentences:
                break
            if used.get(rank, 0) >= per_chunk:
                continue
            chosen.append((rank, s))
            used[rank] = used.get(rank, 0) + 1
        chosen.sort(key=lambda t: t[0])
        return chosen

    def coverage(self, question, retrieved_text):
        """Fraction of the question's content terms found in the given text."""
        q_terms = set(self.embedder.terms(question))
        if not q_terms:
            return 0.0
        have = set(self.embedder.terms(retrieved_text))
        return len(q_terms & have) / len(q_terms)

    # ---- full pipeline ----
    def answer(self, question, k=5, method="exact", min_score=0.15, min_coverage=0.5):
        res = RAGResult(question, method, k)
        retrieved, q_vec = self.retrieve(question, k, method)
        res.retrieved = retrieved
        if not retrieved:                                   # (e) rule 1: no usable embedding
            res.abstained, res.reason = True, "query has no usable embedding (no known terms)"
            res.answer = INSUFFICIENT
            return res
        res.prompt = self.build_prompt(question, retrieved)
        usable = [r for r in retrieved if r.score >= min_score]
        if not usable:                                      # (e) rule 2: similarity threshold
            res.abstained = True
            res.reason = f"best score {retrieved[0].score:.3f} < min_score {min_score}"
            res.answer = INSUFFICIENT
            return res
        chosen = self._extractive_answer(question, q_vec, usable)
        if not chosen:
            res.abstained, res.reason = True, "no sentence shares a term with the question"
            res.answer = INSUFFICIENT
            return res
        # (e) rule 3: term coverage of the question by the SELECTED answer sentences
        res.coverage = self.coverage(question, " ".join(s for _, s in chosen))
        if res.coverage < min_coverage:
            res.abstained = True
            res.reason = (f"selected sentences cover only {res.coverage:.0%} of the question's "
                          f"terms (< {min_coverage:.0%})")
            res.answer = INSUFFICIENT
            return res
        res.answer = " ".join(f"{s} [{rank}]" for rank, s in chosen)
        by_rank = {r.rank: r for r in retrieved}
        res.citations = [by_rank[n] for n in sorted({n for n, _ in chosen})]
        return res


def citations_are_valid(answer, retrieved):
    """True when every [n] in the answer refers to a retrieved chunk (and at least one exists)."""
    nums = [int(n) for n in CITATION_RE.findall(answer)]
    valid = {r.rank for r in retrieved}
    return bool(nums) and all(n in valid for n in nums)


def format_result(res, diagnose=False, show_prompt=False):
    lines = []
    if diagnose:
        lines += [f"== QUERY INSPECTION ==", f"question : {res.question}",
                  f"method   : {res.method}   k={res.k}", "-- retrieval --"]
        if not res.retrieved:
            lines.append("(nothing retrieved: query has no usable embedding)")
        for r in res.retrieved:
            lines.append(f"[{r.rank}] {r.chunk_id}  score={r.score:.4f}  {r.source}  §{r.heading or 'n/a'}")
            lines.append("     " + r.text[:200].replace("\n", " ") + ("..." if len(r.text) > 200 else ""))
    if show_prompt or diagnose:
        lines += ["-- prompt --", res.prompt or "(no prompt built)"]
    if diagnose:
        lines += ["-- generation --",
                  f"abstained={res.abstained}  coverage={res.coverage:.0%}  reason={res.reason or '-'}"]
    lines += ["== ANSWER ==", res.answer]
    if res.citations:
        lines.append("== SOURCES ==")
        for r in res.citations:
            lines.append(f"[{r.rank}] {r.source} (chunk {r.chunk_id}, score {r.score:.3f}) §{r.heading or 'n/a'}")
        if diagnose:
            lines.append(f"citations valid: {citations_are_valid(res.answer, res.retrieved)}")
    return "\n".join(lines)
