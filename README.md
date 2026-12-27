# 🔬 MARIS — Multi-Agent Research Intelligence System

An evidence-grounded, multi-agent scientific research assistant built with **LangGraph**, **hybrid BM25 + dense retrieval (RRF)**, **structured Pydantic extraction**, **cross-paper comparison**, and **claim-level evidence verification** — engineered to run locally on low-resource hardware with a FastAPI backend, Streamlit workspace, circuit-breaker LLM resilience, and reproducible benchmarks.

> **Core philosophy:** Citation *presence* does not prove citation *support*. MARIS separates citation validity from claim-level entailment, tracks verification provenance explicitly (`llm` vs `heuristic` vs `unverified`), and reports measured trade-offs honestly instead of relying on black-box summarization.

---

## 🎯 Objective

Most RAG literature-review prototypes stop at *"retrieve top-K chunks → prompt an LLM → print footnotes."* That fails on real research tasks because:
1. A cited paper may exist in the database while **not actually supporting** the attached claim.
2. Lexical overlap cannot distinguish **entailment** from **contradiction** or **unsupported modifiers**.
3. Silent fallbacks and malformed structured outputs can **inflate apparent support rates**.
4. Uncalibrated retrieval weights or unmeasured rerankers add latency without proven ranking gains.

MARIS is designed to solve these problems through:
- **End-to-end evidence provenance:** Link every generated claim back to verified paper IDs and stored passage (`chunk_id`) records.
- **Claim-level verification:** Classify claims as `supported`, `partially_supported`, `contradicted`, `insufficient_evidence`, or explicitly `unverified` (never silently substituting a heuristic for a failed LLM call).
- **Measurable, versioned evaluation:** Track retrieval quality (nDCG@5, MRR, Recall@5, Precision@5, Chunk Hit@5), abstention, latency (`cold-start`, `warm p50/p95`), and operational reliability (`verification_coverage`, `unverified_rate`) across versioned benchmarks (`v2`, `v3`, `v4`) and preserved E2E artifacts.
- **Production-oriented resilience & API design:** Expose the pipeline via FastAPI with persistent background jobs, error classification, circuit breakers, timeouts, provider failover, and cost/token tracking.

---

## 🏗️ System Architecture

![MARIS v0.2 System Architecture](docs/images/maris_architecture_v2.jpg)

### Pipeline Stages (`src/agents/graph.py`)
1. **Planner (`planner_node`)** — Decomposes the user's research question into 3–5 Lucene-style arXiv boolean sub-queries (`all:`, `ti:`, `abs:`, `AND`, `OR`). Tracks `executed_queries` so retry loops never re-run old sub-queries.
2. **Retriever (`retriever_node`)** — Searches arXiv (auto-ingesting missing PDFs synchronously via `httpx` so it is Streamlit event-loop safe) and queries the hybrid **BM25 + Qdrant RRF index** (`0.7 / 0.3` default weights, optional query-time metadata filtering, opt-in cross-encoder reranking, and cosine-similarity abstention gate). Loops via `retry_gate → planner` if `< 3` chunks are retrieved (up to `max_iterations=3`).
3. **Extractor (`extractor_node`)** — Groups chunks by `paper_id` and uses Pydantic structured output (`ScientificExtractionSchema`) to extract problem statements, methods, datasets, results, limitations, benchmark metrics, and citations linked to `evidence_chunk_ids`. Persists facts to SQLite.
4. **Comparator (`comparison_node`)** — Transforms extracted facts into chronological `PaperComparison` rows, a Markdown comparative matrix, a research timeline, and a limitations/open-problems summary. Persists rows to SQLite.
5. **Synthesizer (`synthesizer_node`)** — Writes a thematic literature review strictly from a database-verified citation pool (`[N]` numeric tags only) using explicit **evidence-grounding rules** (forbidding invented cross-paper lineage and unsupported technical modifiers). Post-processes citations and appends a programmatically generated `### References` section.
6. **Verifier (`verifier_node`)** — Splits the review into atomic cited claims, runs deterministic provenance checks (DB existence, lexical overlap, numeric/multiplier matching), and invokes a **separate LLM verification call** using the hardened lifecycle:
   `primary (JSON-only prompt) → same-provider strict JSON retry (only on MALFORMED_OUTPUT) → fallback provider → explicit UNVERIFIED`.
7. **ErrorHandler (`error_handler_node`)** — Captures unrecoverable node failures cleanly without crashing the pipeline or fabricating results.

### Workspace UI Showcase
![Literature Review](docs/images/literature_review.png)

<img width="1862" height="834" alt="evaluation_dashboard" src="https://github.com/user-attachments/assets/556a2b04-105d-4383-8a4e-5d70a43e16a4" />
<img width="1590" height="816" alt="extracted_facts" src="https://github.com/user-attachments/assets/96f78e39-fe27-4333-af57-db7ad17a7dfa" />
<img width="1625" height="255" alt="references" src="https://github.com/user-attachments/assets/6268a387-0d4a-46e8-b304-46ad3161135f" />
<img width="1560" height="477" alt="citation_network" src="https://github.com/user-attachments/assets/11d20151-3783-46bb-b74c-b5f1bc925ae7" />

---

## 🔬 Methodology

### 1. PDF Ingestion & Section-Aware Grounding
- Downloads arXiv PDFs (`arxiv_client.py`) using regex-safe version stripping (`re.sub(r"v\d+$", "", raw_id)`).
- Parses PDFs with **PyMuPDF (`fitz`)** (`parser.py`), detecting section headers via font-size heuristics (`>= 1.15 × median`) and bold/regex patterns while skipping `References`/`Bibliography`.
- Splits sections into overlapping chunks (`chunk_size=512`, `overlap=64`), assigns deterministic 16-char SHA-256 `chunk_id`s, stores provenance in SQLite, and auto-detects directed citation edges between papers in the corpus.

### 2. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
- Combines **sparse BM25** (`rank-bm25`, disk-cached in `data/bm25_index.pkl` with automatic invalidation on re-index) and **dense cosine similarity** (`Qdrant` + local HuggingFace `all-MiniLM-L6-v2`).
- Uses configurable, Pydantic-validated RRF weights defaulting to **`BM25_WEIGHT=0.7` / `VECTOR_WEIGHT=0.3`** (`rrf_k=60`):
  $$\text{RRF}(c) = \frac{w_{\text{bm25}}}{60 + \text{rank}_{\text{bm25}}(c)} + \frac{w_{\text{vec}}}{60 + \text{rank}_{\text{vec}}(c)}$$
- Batches metadata/chunk hydration via SQL `WHERE ... IN (...)` joins (`get_chunks_batch()`, `get_papers_batch()`) to eliminate N+1 SQLite queries.
- Supports **metadata filtering** (`year_min`, `year_max`, `author`, `category`, `section`) and **opt-in cross-encoder reranking** (`use_reranker=False` by default; `cross-encoder/ms-marco-MiniLM-L-6-v2`, lazy-loaded).

### 3. Claim-Level Evidence Verification
- **Deterministic checks:** verifies paper existence in SQLite, linked chunk count, lexical overlap, and numeric/percentage/multiplier consistency (including `12.5x`, `84.2%`, `0.72`).
- **LLM entailment verdict:** uses `STRICT_JSON_VERIFIER_PROMPT` as the primary call (`prefer_json_primary=True`) validated strictly against `LLMVerdictSchema.model_validate_json()`.
- **Explicit provenance:** records `verification_method` (`llm` | `heuristic` | `none`), `fallback_used`, `provider`, `error_category`, `retry_attempted`, `original_error`, `retry_error`, `fallback_error`, and supplementary `heuristic_diagnostic`.

### 4. Resilience & Observability
- **Error classification (`src/agents/llm.py`):** separates `transient`, `rate_limit` (HTTP 429), `malformed`, and `permanent` errors.
- **Per-provider `CircuitBreaker`:** opens after 3 consecutive *availability* failures (`transient`/`rate_limit`) — **never** trips on `malformed` output quality errors.
- **Hard timeouts, token/cost tracking & LangSmith tracing:** estimates per-call USD costs across Groq and OpenAI models and logs traces asynchronously when `LANGCHAIN_TRACING_V2=true`.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Orchestration** | `LangGraph` (`StateGraph` + `MemorySaver`) | Stateful multi-agent workflow with retry routing & checkpointing |
| **LLM Inference** | `Groq` (primary) / `OpenAI` (fallback) | Planning, extraction, synthesis, and claim verification |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local CPU dense embeddings (384-d) |
| **Reranker (Opt-in)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Lazy-loaded second-stage query–passage reranking |
| **Vector Search** | `Qdrant` (local disk or `QDRANT_URL` server) | Cosine vector store with metadata payload filtering |
| **Keyword Search** | `rank-bm25` (`BM25Okapi` + pickle cache) | Exact-term / acronym retrieval |
| **Relational DB** | `SQLite` (WAL mode, batched joins) | Papers, chunks, citations, sessions, facts, claims, comparisons, jobs |
| **PDF Ingestion** | `PyMuPDF` (`fitz`), `arxiv`, `httpx`, `aiohttp` | Search, download, section-aware parsing |
| **Backend API** | `FastAPI` + `uvicorn` + `BackgroundJobManager` | Async REST API with persistent job status |
| **Frontend UI** | `Streamlit` + `D3.js v6` / `streamlit-agraph` | Interactive workspace, trace panel, verifier panel, citation graph |
| **Validation & Config** | `Pydantic v2` + `pydantic-settings` + `tenacity` | Typed schemas, env validation, retries |
| **Observability & CI** | `LangSmith`, `pytest`, `ruff`, GitHub Actions, Docker | Tracing, regression testing, linting, containerization |

---

## 📊 Verified Benchmarks & Experimental Results

All measurements below are **real, saved outputs** from this repository (corpus: `210` papers, `2,387` chunks, `97` citation edges, `66` downloaded PDFs in `data/maris.db`).

### 1. Batched SQLite Optimization (85-Query v2 Ablation, `K=5`)
Replacing per-row `get_chunk()`/`get_paper()` loops with batched `WHERE ... IN (...)` SQL joins dramatically reduced retrieval tail latency:

| Mode | p95 Before | p95 After | Speedup |
| :--- | :---: | :---: | :---: |
| `bm25` | `0.208s` | **`0.109s`** | **1.9× faster** |
| `vector` | `0.339s` | **`0.041s`** | **8.3× faster** |
| `hybrid` | `2.825s` | **`0.161s`** | **17.5× faster** |
| `hybrid_metadata` | `1.440s` | **`0.317s`** | **4.5× faster** |

### 2. Controlled RRF Weight Sweep (`maris_benchmark_v3.json`, 85 Queries, `rrf_k=60`, `K=5`)
*Note: `v2` is preserved untouched; `v3` contains 15 audited `trade_off_conflict` corrections tagged `audited_from_corpus_titles`.*

| Config (BM25 / Vector) | Recall@5 | Precision@5 | nDCG@5 | MRR | p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.4 / 0.6` *(old default)* | 89.41% | 23.29% | 83.40% | 85.88% | 0.111s / 0.168s |
| `0.5 / 0.5` *(balanced)* | 93.33% | 24.47% | 89.39% | 93.14% | 0.111s / 0.168s |
| `0.6 / 0.4` *(lexical)* | 94.51% | 24.94% | 91.63% | 95.29% | 0.111s / 0.168s |
| `0.7 / 0.3` *(new default)* | **95.69%** | **25.41%** | **93.67%** | **97.06%** | 0.111s / 0.168s |

On the 20-query stratified test split (`maris_benchmark_v3_test.json`), `0.7 / 0.3` reached **98.33% Recall@5, 93.77% nDCG@5, 95.00% MRR** (vs `87.32% / 86.67%` for `0.4 / 0.6`). *Caveat: split was carved from `v3`, so treat it as a consistency check rather than a fully unseen test set.*

### 3. Graded Evidence-Reviewed Benchmark (`maris_benchmark_v4.json`, 14 Answerable + 4 Unanswerable, 0–3 Scale)
Strictly **paper-level** aggregation (chunks deduplicated to parent `paper_id`), cold-start warmup (`44.988s`) reported separately from warm latency, and **95% bootstrap CIs** (`data/eval_v4_report.md`):

| Mode | Graded nDCG@5 (95% CI) | R@5 (≥2) | P@5 (≥2) | MRR (≥2) | Chunk Hit@5 | Warm p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 87.56% `[0.77, 0.96]` | **94.05%** | **31.43%** | 89.52% | 42.26% | **0.032s / 0.039s** |
| `vector` | 82.14% `[0.71, 0.93]` | 91.67% | 30.00% | 82.74% | 41.67% | 0.039s / 0.050s |
| `hybrid_0.4_0.6` | 89.44% `[0.81, 0.96]` | 91.67% | 30.00% | 92.86% | **51.79%** | 0.082s / 0.097s |
| `hybrid_0.7_0.3` | 90.79% `[0.84, 0.96]` | 91.67% | 30.00% | 96.43% | 49.40% | 0.077s / 0.157s |
| `hybrid_0.7_0.3_query_filter` | **91.90%** `[0.85, 0.98]` | 91.67% | 30.00% | **100.00%** | 45.83% | 0.076s / 0.089s |
| `hybrid_0.7_0.3_oracle_filter*` | 94.73% `[0.89, 0.99]` | 95.24% | 31.43% | 100.00% | 49.40% | 0.065s / 0.092s |

*\*`oracle_filter*` uses benchmark category labels as an upper-bound reference only; `query_filter` infers category strictly from raw query text. Note: BM25 leads Recall@5/Precision@5 while hybrid leads nDCG@5/MRR/Chunk Hit@5; 95% CIs overlap at `N=14`.*

- **Retrieval abstention gate (cosine threshold `0.38`):** `4/4` unanswerable abstained (`0.270–0.362`), `14/14` answerable covered (`0.516–0.729`), `0%` false-answer rate on this 18-query initial set.

### 4. Opt-In Cross-Encoder Reranking Trade-Off (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `cand_k=20`, CPU)
Saved in `data/reranker_v4_report.md` (load time: `60.43s`):

| Mode | Graded nDCG@5 | MRR (≥2) | Chunk Hit@5 | Warm p50 / p95 |
| :--- | :---: | :---: | :---: | :---: |
| `C_hybrid_0.7_0.3_query_filter` | 91.90% `[0.85, 0.98]` | 100.00% | 45.83% | **0.148s / 0.278s** |
| `E_hybrid_0.7_0.3_qf_reranker` | **92.14%** `[0.85, 0.98]` | 100.00% | **50.00%** | 3.402s / 5.516s |

**Decision:** Kept `use_reranker=False` by default because `+0.24 pp` nDCG@5 (overlapping 95% CI) did not justify a **~20–23× CPU latency increase** and `60s` model load time.

### 5. Controlled Verifier Lifecycle Progression (Exact Same 8 Baseline Claims & Chunks)
All four artifacts are preserved in `data/e2e_artifacts/`:

| Version | Key Change | LLM Coverage | Unverified | Retries | Verdicts (`S/P/C/I/U`) | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | Original (silent heuristic fallback) | `62.5%` (5/8) | `0` *(3 hidden)* | N/A | `0/1/0/4/0` *(+3 heur.)* | *(in 147.8s)* |
| **`v2`** | Explicit `UNVERIFIED` + strict JSON retry | `62.5%` (5/8) | `3` (37.5%) | `2/2` | `1/1/0/3/3` | `35.33s` |
| **`v3`** | Same-provider retry **before** failover | **`100%` (8/8)** | **`0`** | **`6/6`** | `2/1/0/5/0` | `75.03s` |
| **`v4`** | `STRICT_JSON_VERIFIER_PROMPT` primary | **`100%` (8/8)** | **`0`** | **`0/0`** | `2/3/0/3/0` | **`10.09s` (7.4× faster)** |

### 6. Partial 10-Question E2E `v5` Evaluation (Tightened Grounding Prompt)
Saved in `data/e2e_artifacts_v5/` & `data/e2e_report.md` (`Complete: False` — stopped at `6/10` due to Groq free-tier RPD limit + OpenAI exhausted credits; circuit breaker cleanly opened and fast-failed the last 4 queries):
- **Completed:** `6/10` (`4` answerable + `2/2` unanswerable abstained)
- **Claims:** `32` total | **`21` LLM-verified** (`65.62%` coverage) | `11` explicitly `unverified` (`34.38%`)
- **Verdicts (`S / P / C / I / U`):** **`12 / 4 / 0 / 5 / 11`** (**`57.14%`** supported among LLM-verified)
- **Avg Invalid Citation Rate:** **`0.00%`** | **Total Cost:** `$0.00609` (`20,222` tokens)

---

## 🧩 Engineering Challenges Solved & Lessons Learned

1. **Silent Heuristic Fallback Inflating Support Rates** — In `v1`, all 3 `supported` verdicts came from heuristic fallback after Groq `MALFORMED_OUTPUT` + OpenAI 429. Added explicit `verdict="unverified"`, `verification_method`, and `verification_coverage` so failures never masquerade as verdicts.
2. **Provider Failover Masking Recoverable Errors** — In `v2`, OpenAI's 429 error masked Groq's `MALFORMED_OUTPUT`, skipping strict JSON recovery. Reordering to `primary → same-provider retry → failover → unverified` recovered `6/6` retries and eliminated wasted failover calls.
3. **Structured-Output Latency & Fragility** — Groq's `with_structured_output()` failed 75% of the time on the 8-claim baseline. Switching the verifier primary call to `STRICT_JSON_VERIFIER_PROMPT` + Pydantic validation cut latency **`7.4×`** (`75.03s → 10.09s`) with `100%` first-call success.
4. **N+1 SQLite Lookup Bottleneck** — Replaced per-row lookups with batched `WHERE ... IN (...)` joins, yielding **`17.5×` faster** hybrid p95 latency.
5. **Benchmark Label Quality & Leakage** — Discovered auto-generated `trade_off_conflict` labels penalized correct retrievals (e.g., `FAIR-RAG`, `InfoGain-RAG`), and quantified `+2.83 pp` oracle metadata leakage in `v4`. Preserved all benchmark versions (`v2`, `v3`, `v4`) separately for reproducibility.
6. **Unicode Hyphen Bypass in Overclaim Audits** — The LLM emitted non-breaking hyphen `FAIR‑RAG` (`U+2011`), bypassing a naive ASCII regex and confirming that prompt rules reduce overclaims but cannot replace claim-level verification.
7. **LangGraph Double-Invocation & Retry Duplication** — Accumulated `graph.stream()` updates via `merge_state()` and tracked `executed_queries` so retry loops never re-run old sub-queries.

---

## ⚠️ Honest Architectural Limitations

- **Storage & Job Queue:** Active code uses **SQLite (WAL)** + process-local `ThreadPoolExecutor` (`BackgroundJobManager`). `docker-compose.yml` provisions `postgres`, `redis`, and standalone `qdrant` containers; **only `QDRANT_URL` is wired in app code today** (`postgres` and `redis` are not yet active drivers).
- **Local Qdrant Single-Process Lock:** When `QDRANT_URL` is unset, local disk Qdrant (`data/qdrant_db`) cannot be shared concurrently by two OS processes (`portalocker.exceptions.AlreadyLocked`). Use `QDRANT_URL=http://qdrant:6333` for multi-process access.
- **Fallback Provider Credits:** Cross-provider failover to OpenAI is implemented and unit-tested, but live OpenAI calls in this workspace returned `429 credit_balance_exhausted`.

---

## 🌐 FastAPI Endpoints (`src/api/main.py`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/api/research` | Queue async research job (`202 Accepted`) |
| `GET` | `/api/research/{id}/status` | Poll progress, active node, and job state |
| `GET` | `/api/research/{id}` / `/report` | Retrieve synthesized report, tokens, cost, latency |
| `GET` | `/api/research/{id}/evidence` | Retrieve claim-level verification records & rates |
| `GET` | `/api/research/{id}/comparison` | Retrieve structured `PaperComparison` rows |
| `GET` | `/api/papers` / `/api/papers/{paper_id}` | List indexed papers or inspect paper + citations |
| `GET` | `/api/metrics` | Corpus counts, claims verified, circuit-breaker states |

---

## 🚀 How to Run

### 1. Install & Configure
```powershell
python -m venv .venv
.venv\Scripts\activate

# Core + API + dev dependencies
pip install -e ".[api,dev]"

# Configure environment variables
copy .env.example .env
# Set GROQ_API_KEY (and optionally OPENAI_API_KEY, LANGCHAIN_API_KEY)
```

### 2. Run the Streamlit Research Workspace
```powershell
streamlit run app.py
```

### 3. Run the FastAPI Backend
```powershell
uvicorn src.api.main:app --reload
# Open http://localhost:8000/docs for interactive OpenAPI UI
```

### 4. Run with Docker Compose (with Qdrant Server Mode)
```powershell
docker compose up --build
```
*(API runs on `:8000`, Streamlit UI on `:8501`, Qdrant server on `:6333`.)*

### 5. Run Tests & Evaluations
```powershell
# Full offline unit & integration test suite (50+ tests)
python -m pytest tests/ -v

# Retrieval ablation (bm25, vector, hybrid, metadata, optional --with-reranker)
python src/eval/ablation.py --benchmark data/benchmarks/maris_benchmark_v3.json --k 5

# Graded evidence-reviewed benchmark v4 (with leakage audit, warm latency, abstention)
python src/eval/eval_v4.py

# Lightweight cross-encoder reranking ablation (paired bootstrap CI)
python src/eval/reranker_ablation.py --model cross-encoder/ms-marco-MiniLM-L-6-v2 --cand-k 20

# Resumable 10-question E2E evaluation
python src/eval/e2e_report_eval.py --artifacts-dir data/e2e_artifacts_v5 --skip-existing --inter-query-delay 5

# Claim verifier benchmark
python src/eval/verify_benchmark.py            # deterministic baseline
python src/eval/verify_benchmark.py --use-llm  # live LLM + deterministic
```

---

## 📁 Repository Structure

```text
├── app.py                        # Streamlit workspace UI + D3 citation graph
├── Dockerfile                    # Container image for API & UI
├── docker-compose.yml            # API, UI, Qdrant server, Postgres, Redis
├── pyproject.toml                # Package metadata & optional extras (api, postgres, dev)
├── .github/workflows/ci.yml      # Ruff lint + pytest + offline eval CI
├── docs/images/                  # Architecture diagram & UI screenshots
├── scripts/                      # Benchmark builders, audit scripts, env setup
├── src/
│   ├── config.py                 # Pydantic Settings (RRF weights, reranker, QDRANT_URL)
│   ├── agents/
│   │   ├── state.py              # Typed ResearchState & artifact models
│   │   ├── llm.py                # Error taxonomy, CircuitBreaker, failover, cost tracker
│   │   ├── nodes.py              # Planner, Retriever, Extractor, Synthesizer
│   │   ├── comparison.py         # PaperComparison engine & timeline renderer
│   │   ├── verifier.py           # Claim-level verifier (JSON-primary + recovery lifecycle)
│   │   └── graph.py              # LangGraph StateGraph, MemorySaver, ErrorHandler
│   ├── ingestion/                # arXiv client, PyMuPDF parser, ingestion pipeline
│   ├── storage/                  # SQLite (WAL + batch joins), Qdrant+BM25, reranker
│   ├── api/                      # FastAPI app, schemas, BackgroundJobManager
│   └── eval/                     # Metrics, ablation, RRF sweep, v4 eval, reranker, E2E
└── tests/                        # Offline unit, integration & regression tests
```

---

## 🔮 Next Milestones

1. Complete the remaining 4 queries of the 10-question `v5` E2E suite (`e2e_conflict_01`–`e2e_method_02`) once API quota resets, and perform a human audit on a sample of claims.
2. Validate live **Qdrant server mode** in Docker Compose (persistence across restarts, concurrent API/eval reads without file locks).
3. Wire **PostgreSQL + Celery/Redis** to replace SQLite + in-process `ThreadPoolExecutor` for true multi-worker production deployment.
4. Expand `maris_benchmark_v4.json` to 40–50 independently authored answerable questions and 15–20 unanswerable questions, and evaluate a stronger dense embedding model (`BAAI/bge-base-en-v1.5` vs `all-MiniLM-L6-v2`).

---

## 📄 License

MIT
