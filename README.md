# Atrisi Campus Notice Q&A

[![Tests](https://github.com/PremAnthati/atrisi-campus-notice-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/PremAnthati/atrisi-campus-notice-qa/actions/workflows/tests.yml)

Atrisi answers campus questions with cited excerpts, flags disagreements, and identifies details the notices cannot establish. Try the question form, registration checklist, filterable notice archive, and evaluation dashboard in the Streamlit app.

![Atrisi demo showing a cited answer, the notice archive, and the evaluation dashboard](docs/demo.gif)

## Evaluation

The benchmark has 76 project-authored questions labeled with gold passage IDs, question type, and expected answer state. The original 26 questions are development data. The table uses the 50 additional questions after error analysis. A separate evaluation of 65 public PDFs tests page retrieval.

| Method | Recall@3 | MRR@12 | Correctly abstained | Exact answer |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 87.0% | 0.766 | 9/9 | 40/50 |
| MiniLM semantic | 97.1% | 0.953 | 9/9 | 44/50 |
| Weighted hybrid | 92.4% | 0.916 | 9/9 | 43/50 |
| Hybrid + fact-type reranker | **97.1%** | **0.981** | **9/9** | **45/50** |
| Previous clause-search hybrid | 94.8% | 0.923 | 9/9 | 44/50 |

Recall is the mean fraction of gold passages found in the first three results. MRR is the mean reciprocal rank of the first gold passage within 12 results. Both use 43 questions with gold evidence, including labeled conflicting variants. Correct abstention means emitting no claims on the nine questions requiring full abstention. Exact answers match state, accepted citations, and gap labels. Five answerable questions still abstain.

The first pass with the reranker scored 40/50 exact answers. Five parser fixes raised it to 45/50 on the same dataset. The [one-page error analysis](docs/error-analysis.md) records the cases and remaining misses. The [independent collection packet](docs/independent-questions.md) specifies how to add 15–20 unseen human-authored questions as a separate split. No independent responses are included.

### Conflict and confidence

The API exposes four states: **answerable**, **partially answerable**, **conflicting**, and **not in notices**. A response with a supported detail and a separate disputed detail uses the partial state and marks that specific conflict. The app shows cited passages and the lowest cosine similarity of the passages used.

- **Fusion.** Lexical and semantic results each contribute 12 candidates. Weighted reciprocal rank fusion uses `1 / (60 + rank)` with 25% lexical and 75% semantic weight. On development, the reranked 25% setting reached 100% Recall@3, versus 95.7% at 50% and 75% lexical weight. The constant 60 was carried forward from the original system and was not swept.
- **Similarity.** The development sweep tested cutoffs from 0.00 to 0.65 in 0.05 increments. A cutoff of 0.30 was the highest that preserved all 29 development claims and 26/26 exact answers. At 0.35, an answer was lost. The cutoff did not improve abstention over the existing evidence rules on this dataset.
- **Seeded conflicts.** 24 true positives, 24 true negatives, three false positives, and zero false negatives across 51 scenarios yielded **88.9% precision** and **100% recall**. Seeds vary deadlines, fees, and document requirements. Equivalent paraphrases caused the three false positives.

### Extractive versus generated

Qwen 2.5 0.5B Instruct can summarize evidence the answer policy already accepted. It uses constrained JSON with the allowed citation IDs and claim count. Exact quotes pass by text equality. Paraphrases also need a quantity check and a separate entailment verdict from the local model. An invalid draft falls back to excerpts.

| Same 20 test cases | Supported claims | Verbatim claims | Candidate accepted |
| --- | ---: | ---: | ---: |
| Extractive | 31/31 | 31/31 | 20/20 |
| Verified local model | 31/31 | 28/31 | 20/20 |

The developer-reviewed faithfulness gap was **0 percentage points** in this sample. The model copied most passages, and the entailment pass uses the same model family. Before constraining the schema, 10/20 drafts needed fallback because of repeated or malformed claim arrays. See the [claim audit](results/generation-audit.json) and [full evaluation](results/evaluation.json).

### Warm-request latency

CPU measurements on macOS arm64. Retrieval timing uses 50 test questions after model startup. Generation timing uses the 20 cases above. Values omit browser rendering, downloads, and cold model initialization.

| Stage | p50 | p95 |
| --- | ---: | ---: |
| BM25 | 0.095 ms | 0.172 ms |
| MiniLM embedding | 2.591 ms | 4.009 ms |
| FAISS search | 0.026 ms | 0.043 ms |
| Fusion | 0.017 ms | 0.022 ms |
| Rerank | 0.044 ms | 0.078 ms |
| Extractive request | 2.850 ms | 4.411 ms |
| Local generation | 564 ms | 1,215 ms |
| Verification | 0.003 ms | 203 ms |

API cost was **$0/query**. Local compute and hosting costs were not included. The app logs stage durations without question text, evidence, or visitor identifiers.

### Public-document study

The [manifest](data/pdf_manifest.json) identifies 65 official academic forms, circulars, and notices. The pipeline processes up to 20 pages per PDF, stores page citations, runs OCR on sparse pages, creates overlapping text windows, keeps extracted table headers with rows, and adds ISO date tokens to the index while preserving source text. Across 201 pages, OCR recovered 66 of 69 sparse pages. Two OCR attempts failed. The table pass extracted 454 rows across 41 pages.

On nine labeled page queries, native text with whole-page BM25 found **4/9** gold pages in the top three. The improved pipeline found **8/9**. One revised fee-table question regressed. The PDF study measures ingestion and page recall, while the app’s answer policy uses the smaller fictional corpus. PDFs and their full text stay in the local cache. [IIT Delhi circulars](https://academics.iitd.ac.in/circulars/) · [IIT Delhi academic downloads](https://academics.iitd.ac.in/downloads/) · [University of Delhi notices](https://www.du.ac.in/index.php?page=notifications) · [PDF study report](results/pdf-study.json)

## Architecture

```mermaid
flowchart LR
    A[Validated fictional notices] --> B[BM25 index]
    A --> C[MiniLM and FAISS IP]
    A --> D[De-duplicated conflict map]
    Q[Student question] --> B
    Q --> C
    B --> F[Weighted rank fusion]
    C --> F
    F --> R[Topic and fact-type reranker]
    R --> E[Evidence and similarity checks]
    D --> E
    E --> X[State, excerpts and citations]
    E --> G[Optional local Qwen summary]
    G --> V[Citation, quantity and entailment checks]
    V --> X
```

See the [project write-up](docs/write-up.md) for design choices and limitations.

## Run and reproduce

Use Python 3.11. Semantic search downloads a pinned MiniLM model on first use and checks its file digests. Keyword search remains available if the model cannot load.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m streamlit run app.py
.venv/bin/python -m unittest discover -v
.venv/bin/python -m campus_qa.evaluation --output .checks/evaluation.json
```

For local generation, start llama.cpp on loopback with Qwen 2.5 0.5B Instruct Q4_K_M. The measured build was `b8648`, CPU-only with four threads. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b8648) · [Pinned Qwen weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/86f60ae2a8088345fd4956a5c555a1c393286e68)

```bash
llama-server --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8093 --ctx-size 2048 --parallel 1 --threads 4 --n-gpu-layers 0 --log-disable
ATRISI_LLAMA_PORT=8093 .venv/bin/python -m streamlit run app.py
.venv/bin/python -m campus_qa.evaluation --generation-port 8093 --output .checks/evaluation-with-generation.json
```

For the PDF study on macOS, use the included Vision helper. On other platforms, provide Tesseract language data to PyMuPDF and omit `--ocr-helper`. OCR results can vary by engine.

```bash
.venv/bin/python -m pip install --only-binary=:all: -r requirements-pdf.txt
mkdir -p .checks
swiftc -module-cache-path .checks/swift-cache scripts/ocr.swift -o .checks/pdf-ocr
.venv/bin/python -m campus_qa.pdf_study --download --ocr-helper .checks/pdf-ocr --output .checks/pdf-study.json
```

## Deploy

Use [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) with repository `PremAnthati/atrisi-campus-notice-qa`, branch `main`, entry point `app.py`, and Python 3.11. The hosted app uses extractive answers. It needs no API secrets. The local-model toggle appears when the configured loopback server is enabled.

## At 10,000 documents

- Store original URLs, checksums, publication dates, effective terms, audience, supersession links, and extraction versions in a document registry. Index page-linked passages from changed documents only. Validate a new corpus version and build its index before switching the active version atomically.
- Benchmark current FAISS flat search against HNSW or IVF on held-out queries before choosing an approximate index. PostgreSQL with pgvector is an option when filterable term, audience, document-version, and ACL metadata must live with the vectors. Keep a separate lexical index for exact codes and dates.
- Cache embeddings by normalized passage hash and model revision. Key retrieval caches by corpus version and query policy, and use a bounded TTL for non-sensitive inputs. Track cold and warm p50/p95, exact answers, conflict false positives, fallback rates, and independent-query performance before moving a version into service.
