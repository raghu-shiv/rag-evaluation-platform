# RAG Evaluation Platform

A locally runnable retrieval augmented generation service with PostgreSQL 16, pgvector, asynchronous FastAPI/SQLAlchemy, OpenRouter embeddings and generation, and DeepEval quality and regression reports. Evaluation calls the live HTTP API. Ordinary tests mock external model calls and do not need an API key.

## Architecture

`POST /documents` extracts PDF, TXT, or Markdown text, chunks it, requests embeddings, and stores source documents and vectors in PostgreSQL. `POST /query` embeds a question, ranks chunks by pgvector cosine distance using an HNSW index that supports incremental ingestion, prompts the configured chat model with the selected contexts, and returns the answer, contexts, latency, token counts, and optional estimated cost. The `app/evaluate.py` runner sends every JSONL evaluation case through that API and uses DeepEval's Faithfulness, Answer Relevancy, Contextual Precision, and Contextual Recall metrics against the real response.

```text
PDF/TXT/MD -> extraction/chunking -> OpenRouter embeddings -> PostgreSQL + pgvector
                                                            |
question -> embedding -> cosine top-k retrieval ------------+
                                                            v
            OpenRouter answer <- contexts <- API response -> DeepEval report
```

## Project structure

```text
app/                 API, settings, database models, RAG and evaluation runner
alembic/             PostgreSQL schema migration
data/                knowledge base and 30 versioned evaluation cases
tests/               unit, API, evaluation, and optional PostgreSQL checks
reports/             generated local JSON reports (git ignored)
Dockerfile           Python 3.12 app image
docker-compose.yml   app and persistent PostgreSQL 16/pgvector
```

## Prerequisites

- Docker Desktop with Compose (recommended local path)
- OpenRouter API key for ingestion, answer generation, and DeepEval judge calls
- PowerShell 7 or Windows PowerShell 5.1
- For running commands outside Docker: Python 3.12 and uv

The model prices are intentionally not assumed. Set the input and output USD per million token prices for the selected chat model, plus the embedding model's input price, if cost estimation is wanted. Without those values, the API and report return `null` cost. Query reports include embedding token usage; ingestion requests are not part of a query report.

## Windows PowerShell quick start

From this directory:

```powershell
Copy-Item .env.example .env
notepad .env # set OPENROUTER_API_KEY; optionally set explicit model prices
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Compose waits for PostgreSQL health, then the app container runs `alembic upgrade head` before starting Uvicorn. PostgreSQL data persists in the `postgres_data` named volume. To stop while retaining data: `docker compose down`. To remove the database volume too: `docker compose down -v`.

## Environment configuration

Copy `.env.example` to `.env`. Important settings:

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Async SQLAlchemy URL (Compose overrides host to `db`) |
| `OPENROUTER_API_KEY` | OpenRouter API credential |
| `OPENROUTER_BASE_URL` | OpenRouter API endpoint (default `https://openrouter.ai/api/v1`) |
| `OPENROUTER_CHAT_MODEL` | OpenRouter chat model slug, such as `openai/gpt-4o-mini` |
| `OPENROUTER_EMBEDDING_MODEL` | OpenRouter embedding model slug, such as `openai/text-embedding-3-small` |
| `SSL_CERT_FILE` | Optional container path to a trusted PEM CA bundle when a corporate proxy intercepts HTTPS; mount the file under `certs/` |
| `EMBEDDING_DIMENSIONS` | Must match the chosen embedding model and database vector column; default 1536 |
| `DEFAULT_TOP_K` | Default number of retrieved chunks |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Word based chunk settings |
| `RETRIEVAL_MODE` | `normal` or `degraded` (degraded intentionally returns no contexts) |
| `MODEL_INPUT_USD_PER_1M_TOKENS`, `MODEL_OUTPUT_USD_PER_1M_TOKENS`, `EMBEDDING_USD_PER_1M_TOKENS` | Optional selected model price configuration |
| `DEEPEVAL_THRESHOLD` | Per metric passing threshold |

The first migration creates the pgvector extension. To run it manually in a local uv environment, use `uv run alembic upgrade head`.

## Upload and query

Upload the included sample handbook:

```powershell
curl.exe -F "file=@data/knowledge_base.txt" http://localhost:8000/documents
```

Ask a question (returned contexts are included in every response):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query `
  -ContentType 'application/json' `
  -Body '{"question":"How much does annual membership cost?","top_k":4}' | ConvertTo-Json -Depth 8
```

List or delete documents with `GET /documents` and `DELETE /documents/{id}`. Interactive API docs are at `http://localhost:8000/docs`.

## Evaluation and regression

The 30 cases in `data/evaluation_cases.jsonl` include input, expected answer, expected retrieval context, and category. The runner calls the running API and makes real DeepEval judge calls through OpenRouter using the configured chat model; provider calls may incur charges. OpenRouter's OpenAI-compatible base URL supports the SDK clients used here for chat and embeddings. Check the [OpenRouter embeddings docs](https://openrouter.ai/docs/api_reference/embeddings) for available embedding models and the [quickstart](https://openrouter.ai/docs/quickstart) for API setup.

```powershell
# Record a baseline report; its passed value reflects metric thresholds only
uv run python -m app.evaluate --baseline
# Or in Docker, where uv is available in the app image:
docker compose exec app uv run --no-sync python -m app.evaluate --baseline

# Evaluate current behavior, apply metric threshold and compare to baseline
docker compose exec app uv run --no-sync python -m app.evaluate --tolerance 0.05
```

Each JSON report has a run ID, creation time, dataset path/SHA-256/case count, model settings, retrieval mode, thresholds, case-level metric results, latency means/p95, token totals, optional estimated cost, baseline ID, metric deltas, and regression failures. `metric_thresholds_passed` reports the metric gate, `regression_passed` reports the baseline comparison (`null` for a baseline run), and `passed` is the overall result. A normal run passes only when both applicable checks pass; the CLI exits 0 for pass, 1 for a quality/regression failure, and 2 when the runner itself cannot complete.

Each metric result has `status: "completed"` with a numeric score, or `status: "error"` with a `null` score, `error_type`, and provider/metric error reason. Execution errors are not treated as zero scores, and other metrics and cases continue. The CLI prints `METRIC ERROR` separately from `THRESHOLD FAIL` so provider issues are easy to distinguish from evaluated quality failures. Mean scores omit errored executions; any metric execution error still fails the threshold gate. If pricing is unset, estimated cost stays `null`.

Use these repeatable commands from the repository root:

```powershell
# Baseline: metric thresholds apply; regression_passed is null
docker compose exec app uv run --no-sync python -m app.evaluate --baseline

# Normal run: metric thresholds and regression comparison both apply
docker compose exec app uv run --no-sync python -m app.evaluate --tolerance 0.05
```

The automated suite covers API validation and document operations, mocked ingestion, extraction/chunking/retrieval/cost behavior, dataset validation, all four metrics and execution errors, report gates, client reuse, and HTTP error messages. The PostgreSQL integration check remains optional and verifies pgvector, the HNSW cosine index, and vector query compatibility when `TEST_DATABASE_URL` is set.

## Testing and local development

```powershell
uv sync --group dev
uv run pytest -q
uv run ruff check .
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

Tests for chunking, pricing, dataset integrity, regression logic, and API behavior use no model provider. The PostgreSQL integration test is skipped unless `TEST_DATABASE_URL` is set. For a database-backed run, start Compose, then set `$env:TEST_DATABASE_URL = 'postgresql+asyncpg://rag:rag@localhost:5432/rag_eval'` before `uv run pytest -q`. `uv.lock` pins the resolved dependency graph.

## Troubleshooting

- **Database connection refused:** wait for `docker compose ps`; inspect `docker compose logs db app`.
- **OpenRouter 503:** set `OPENROUTER_API_KEY` in `.env` and recreate the app with `docker compose up -d --build app`.
- **TLS `CERTIFICATE_VERIFY_FAILED` from OpenRouter:** if Windows antivirus or a proxy inspects HTTPS, run `./scripts/export_windows_ca_bundle.ps1` in PowerShell to export the public root certificates Windows already trusts. Set `SSL_CERT_FILE=/certs/windows-trusted-roots.pem` in `.env`, then run `docker compose up -d --force-recreate app`. The generated bundle is ignored by Git and mounted read-only. On other systems, use the trusted PEM CA bundle provided by the network administrator. Keep certificate verification enabled; do not set verification to false.
- **Embedding dimension error:** keep the configured model dimension and migration vector dimension aligned; changing dimensions requires a deliberate schema migration and re-ingestion.
- **Empty retrieval:** upload documents before querying and confirm ingestion returned a nonzero `chunk_count`.
- **Evaluation baseline missing:** run the baseline command first against normal retrieval.
- **Evaluation failures:** inspect `passed`, `metric_thresholds_passed`, and `regression_passed`. Review `cases[].metrics` for completed score/reason results; `status: "error"` and `error_type` indicate metric execution/provider problems, while `THRESHOLD FAIL` indicates a completed score below threshold. Model judge scores vary, so use a stable model and explicit threshold for comparisons.
- **Cost is null:** set both model pricing environment values using the selected model's current published prices.
