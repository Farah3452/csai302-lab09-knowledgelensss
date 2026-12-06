# KnowledgeLens — semantic search + RAG over the CSAI302 Lab 02–08 guides

Individual solution for Lab 09 (practice case study). Pure Python + NumPy; scikit-learn is used **only**
for TF-IDF embeddings. Exact k-NN, the simplified HNSW index, chunking, retrieval, prompt construction,
extractive answering and the evidence rule are all implemented in this code (no FAISS / hnswlib / vector DB / RAG framework).

## 1. Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Get the documents

The document collection is the Markdown files of Labs 02–08 in the course repository. Clone it next to the code
(the default folder name is `csai302-course`):

```powershell
git clone https://github.com/7ossam-amir/csai302-course
```

(If it lives elsewhere, pass `--repo <path>`.) `corpus.py` loads every `.md` file under `labs/lab02` … `labs/lab08`
(README guides, practice task files and worksheets), 19 files in total.

## 3. Run the application

```powershell
python main.py "What does a tombstone do in an LSM tree?"
python main.py "What do the redo pass and the undo pass each do with CLR records?" --method hnsw --k 5 --diagnose
python main.py "What is the capital of Australia?" --debug-prompt
```

| option | meaning | default |
|---|---|---|
| `question` | natural-language question | – |
| `--method exact\|hnsw` | search method | exact |
| `--k` | number of chunks retrieved | 5 |
| `--chunk-size`, `--overlap` | words per chunk / overlapping words | 100 / 20 |
| `--min-score` | evidence rule 2: minimum cosine similarity | 0.15 |
| `--min-coverage` | evidence rule 3: min. fraction of question terms covered by the answer sentences | 0.5 |
| `--M`, `--ef` | HNSW neighbours per layer / search beam width | 8 / 50 |
| `--debug-prompt` | print the full prompt | off |
| `--diagnose` | query inspection: method, ranked results, prompt, answer, citation validity, abstention reason | off |

## 4. Experiments and tests

```powershell
python benchmark.py        # exact vs HNSW (ef=10, ef=50): recall@10, time, HNSW trace -> benchmark_results.txt
python evaluate_rag.py     # five RAG questions + k=2/5 and chunk 100/20 vs 200/40 -> rag_eval_results.json
python -m pytest -q        # six tests (runs only test_search.py);  or:  python test_search.py
```

`benchmark.py` is deterministic (seed 42) except for the timings, which depend on the machine.

## 5. Files

`main.py` CLI · `corpus.py` document loading · `chunking.py` · `embedding.py` TF-IDF · `exact_search.py` cosine + exact k-NN ·
`hnsw.py` simplified HNSW · `rag.py` retrieval, prompt, extractive answer, evidence rule, citation check ·
`benchmark.py` · `evaluate_rag.py` + `rag_questions.json` · `test_search.py` · `REPORT.md`.
