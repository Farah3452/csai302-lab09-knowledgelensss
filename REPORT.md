# REPORT — KnowledgeLens (Lab 09)

Corpus: the 19 Markdown files under `labs/lab02` … `labs/lab08` of `csai302-course` → 310 chunks at 100 words / 20 overlap
(196 chunks at 200/40). Embedding: one TF-IDF model (scikit-learn, English stop words, sublinear tf) fitted on the chunks and
reused for every query. Vectors are L2-normalised, so cosine similarity = dot product.

## 1. Design choices

- **Chunking** (`chunking.py`): each file is split by Markdown headings (headings inside code fences are ignored); inside each section a
  word window of `chunk_size` words slides with step `chunk_size − overlap`. Each chunk keeps its nearest heading, source path and a
  unique id (`c0000`…). Empty chunks are never created. Heading text is added to the text that is *embedded*, not to the stored chunk text.
- **Exact search** (`exact_search.py`): cosine against every row with NumPy, sorted by (−score, index) for deterministic ties.
- **HNSW** (`hnsw.py`): level = ⌊−ln(U)·1/ln M⌋ from a seeded `random.Random`; every node is in layer 0. Insertion links the node to its M
  nearest nodes of each of its layers (exhaustive selection), links are bidirectional, and a neighbour list is pruned to its closest
  2M (layer 0) / M (upper layers) entries when it overflows. Query: greedy descent on layers top…1, then best-first search on layer 0
  with a visited set, a min-heap of candidates and a max-heap of the best `ef` results. `M` and `ef` are parameters (`ef` is raised to `k` if smaller).
- **Prompt** (`rag.build_prompt`): numbered evidence `[n] (source, section) text`, the question, and an instruction to answer only from the
  evidence and cite `[n]`. `--debug-prompt` / `--diagnose` print it.
- **Answer generation**: offline *extractive* method. Retrieved chunks are split into sentences (bullets and bold labels handled); a sentence is
  scored by the idf²-weighted overlap with the question terms, boosted by its chunk's score. Up to 3 sentences (≤ 2 per chunk) are returned,
  each followed by the number `[n]` of the chunk it was copied from, so citations can only refer to retrieved chunks
  (`citations_are_valid` checks this).
- **Evidence rule** (three rules, any of which gives `INSUFFICIENT EVIDENCE`): (1) the question has no usable embedding (no known term); (2) no retrieved
  chunk reaches `min_score` (0.15); (3) the *selected answer sentences* cover less than `min_coverage` (50 %) of the question's content terms,
  or no sentence shares a term with the question. Rule 3 exists because a similarity threshold alone does not show that an answer is supported.

## 2. Vector-search benchmark (`benchmark.py`)

1000 random unit vectors, 64 dimensions, 10 random unit queries, seed 42, k = 10, M = 8 (build 0.4 s; nodes per layer 0…4: 1000, 129, 20, 5, 1).

| method | ef | mean recall@10 | mean query time (ms) | mean distance computations |
|---|---|---|---|---|
| exact | – | 1.000 | 0.56 | 1000 |
| HNSW | 10 | 0.590 | 0.16 | 188 |
| HNSW | 50 | 0.890 | 0.44 | 467 |

Timings come from one run on my machine and vary between runs; recall and distance counts are deterministic.

**Trade-off.** `ef` is the beam width on layer 0. A small beam stops after few expansions (188 distance computations instead of 1000), which is fast but misses true
neighbours (recall 0.59). A larger beam explores more of the graph, so recall rises to 0.89 but the cost rises to 467 computations and ≈ 2.7× the time.
Even `ef = 50` is below 1.0 because the search is greedy and the graph is only approximate. Random Gaussian vectors in 64 dimensions have almost no cluster
structure, which is a hard case for graph search. With only 1000 vectors the exact NumPy scan is one vectorised matrix product, so the wall-clock advantage is small;
the saving in distance computations is what grows with the collection size.

### HNSW trace (query 1, ef = 50)

```
entry point = node 520 (top layer 4), dist=0.7854
layer 4: greedy search settled on node 520 (dist=0.7854) -> descend to layer 3
layer 3: greedy search settled on node 520 (dist=0.7854) -> descend to layer 2
layer 2: greedy search settled on node 520 (dist=0.7854) -> descend to layer 1
layer 1: greedy search settled on node 350 (dist=0.7601) -> descend to layer 0
layer 0: ef=50, expanded 53 nodes, visited 451
final candidates (node ids, best first): [628, 870, 106, 800, 28, 581, 444, 348, 281, 563]
exact top-10 ids : [628, 870, 997, 106, 659, 800, 28, 145, 581, 444]
HNSW  top-10 ids : [628, 870, 106, 800, 28, 581, 444, 348, 281, 563]
```
The descent stays on node 520 until layer 1, where it moves to node 350, then layer 0 finds 7 of the 10 exact neighbours (997, 659 and 145 are missed).

## 3. RAG evaluation (`evaluate_rag.py`, chunk 100/20, k = 5, exact search)

Expected sources were written in `rag_questions.json` before running. "Supported?" is my manual check of each answer sentence against the source text.

| # | Question (type) | Expected | Retrieved (rank, score, section) | Answer & citations | Supported? |
|---|---|---|---|---|---|
| Q1 | What does a tombstone do in an LSM tree? (direct) | lab04/README.md, section "LSM tree" | [1] 0.305 lab04 "B+ tree vs LSM tree"; **[2] 0.289 lab04 "LSM tree"**; [3] 0.272, [4] 0.259, [5] 0.249 (all lab04) | 3 sentences: a delete writes a special marker that hides older versions of the key **[2]** (the real answer); two general LSM sentences [1], [2] | **Yes.** All sentences are verbatim from the cited chunks. The first sentence is true but does not answer the question. |
| Q2 | Why does a database never undo the same rollback work twice after repeated crashes? (paraphrase, no shared wording) | lab08/README.md, "Why CLRs matter" | [1] 0.227 lab08 "Home implementation practice"; **[2] 0.217 lab08 "Why CLRs matter"**; [3] 0.200 lab08 practice task; [4] 0.145; [5] 0.131 (lab05, irrelevant) | Sentence from [2]: "C is never undone a second time, and each update gets at most one CLR, so undo work is bounded…" plus two task-description sentences [1], [3] | **Partly.** The sentence from [2] is correct and answers it; [1] and [3] are assignment text, not explanations. |
| Q3 | What do the redo pass and the undo pass each do with CLR records? (two passages) | lab08/README.md "2. Redo" + "3. Undo"/"Why CLRs matter" | [1] 0.385 lab08 worksheet; **[2] 0.316 "2. Redo"**; **[3] 0.240 "Why CLRs matter"**; [4] 0.223; [5] 0.220 | Two worksheet instruction sentences [1] + "After restart, redo replays the CLR … and undo starts at the CLR, jumps to its undo_next_lsn" **[3]** | **Partly.** The sentence from [3] covers both halves correctly; the [1] sentences are instructions. The "Redo" chunk [2] was retrieved but not used. |
| Q4 | What is the capital of Australia? (unrelated) | unsupported | nothing (no usable embedding) | `INSUFFICIENT EVIDENCE…` | **Correct abstention** (rule 1). |
| Q5 | Why does the redo pass of ARIES skip all CLR records? (false premise) | unsupported premise | **[1] 0.287 "2. Redo: repeat history"**; [2] 0.249 worksheet; [3] 0.211; [4] 0.203; [5] 0.199 | "Redo writes no log records. [1]" + a worksheet instruction [2] + a summary sentence [4] | **Failure.** The sentences are true, but the system neither corrects the premise nor abstains. The retrieved chunk [1] actually says redo replays every UPDATE *and every CLR*. |

### Comparison on Q3: k and chunking (same TF-IDF model, exact search)

| chunking | #chunks | k | top-1 score | "Why CLRs matter" chunk retrieved? | coverage | answer quality |
|---|---|---|---|---|---|---|
| 100/20 | 310 | 2 | 0.385 | no | 100 % | Worksheet instructions + "Redo writes no log records." Undo half unsupported. |
| 100/20 | 310 | 5 | 0.385 | yes (rank 3) | 80 % | Contains the sentence explaining both redo and undo behaviour for CLRs. **Best.** |
| 200/40 | 196 | 2 | 0.288 | no | 100 % | Same as 100/20, k = 2. |
| 200/40 | 196 | 5 | 0.288 | yes (rank 3) | 100 % | Cites the right chunk, but the selected sentence ("A CLR records the restored value…") does not explain redo vs undo. |

Observations: (i) k = 2 misses the second passage a two-part question needs; k = 5 retrieves it but also brings noise. (ii) Larger chunks lower all cosine scores
(more words dilute the TF-IDF vector) and produce fewer, less specific chunks; their coverage is higher only because a longer chunk contains more of the question's words, which
does not mean it is more relevant. For this question 100/20 gave the better final answer.

## 4. Failure analysis and limitations

**Failure explained (Q5, generation + retrieval design).** Retrieval worked: the top chunk is the "Redo" section, which contradicts the premise. The failure is in generation: the extractive
method only copies sentences that share words with the question and has no way to *compare* the question's claim with the evidence. The three evidence rules test lexical overlap, not truth,
so the question's words ("redo", "CLR", "ARIES", "skip") are all present and the rule passes. `--diagnose` shows this: retrieval correct, `abstained=False`, coverage 86 %. A language model or an
entailment check would be needed to detect an unsupported premise.

Other limitations:
- TF-IDF is lexical, not semantic. The paraphrased Q2 only worked because "undone", "crashes" and "rollback" also appear in the guide; a question with no shared words (Q4 style) is simply abstained.
- Practice-task files and worksheets use the same vocabulary as the guides and often outrank the explanatory sections (Q3 rank 1). Including them is a choice; restricting the corpus to the `README.md` guides would reduce this noise.
- Sentence splitting is heuristic (Markdown bullets, tables and code lines can produce fragments); extractive answers can be incomplete or contain off-topic sentences next to the right one.
- The evidence rule thresholds (0.15 and 50 %) were set by trial on a few examples, not tuned on a held-out set; five questions are far too few to claim general accuracy.
- The HNSW is simplified (exhaustive neighbour selection, simple pruning), so construction is O(n²) and would not scale to large collections; the benchmark uses random vectors, not the TF-IDF vectors.
