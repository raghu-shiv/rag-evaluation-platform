# RAG Evaluation Platform

A locally runnable retrieval-augmented generation (RAG) service with PostgreSQL 16, pgvector, asynchronous FastAPI/SQLAlchemy, OpenRouter embeddings and generation, and DeepEval quality and regression reports. Evaluation calls the live HTTP API and uses the configured DeepEval judge. Ordinary tests mock external model calls and do not need an API key.

## Architecture

The platform has two connected workflows:

1. **RAG application:** documents are ingested and indexed. A question is embedded, relevant chunks are retrieved from pgvector, and the chat model generates an answer using those chunks.
2. **Evaluation platform:** a versioned dataset is sent through the same HTTP API. DeepEval evaluates the returned answers and contexts, while policy checks and baseline comparison produce a structured report.

The diagram separates the **offline ingestion path**, the **online question-answering path**, and the **evaluation path**. The arrows show the actual direction of data flow.

```mermaid
flowchart TB
    subgraph INGEST["1. DOCUMENT INGESTION — when documents are uploaded"]
        direction LR
        FILES["PDF · TXT · Markdown"] --> API_DOC["FastAPI<br/>POST /documents"]
        API_DOC --> EXTRACT["Extract text<br/>and split into chunks"]
        EXTRACT --> EMBED_DOC["OpenRouter<br/>embedding model"]
        EMBED_DOC -->|"chunk vectors + metadata"| STORE[("PostgreSQL 16<br/>pgvector + HNSW")]
    end

    subgraph QUERY["2. LIVE RAG QUERY — for each user question"]
        direction LR
        QUESTION["User question"] --> API_QUERY["FastAPI<br/>POST /query"]
        API_QUERY --> EMBED_QUERY["OpenRouter<br/>query embedding"]
        EMBED_QUERY --> SEARCH["pgvector cosine-distance search<br/>rank chunks and select top-k"]
        SEARCH --> CONTEXT["Retrieved context<br/>selected text chunks"]
        CONTEXT --> PROMPT["Build prompt<br/>question + context"]
        PROMPT --> GENERATE["OpenRouter<br/>chat model"]
        GENERATE --> ANSWER["API response<br/>answer + retrieved contexts"]
    end

    STORE -->|"stored vectors"| SEARCH

    subgraph EVAL["3. EVALUATION — exercises the live API"]
        direction LR
        DATASET["Versioned evaluation dataset<br/>questions + expected answers/context"]
        DATASET --> RUNNER["Evaluation runner<br/>app.evaluate"]
        RUNNER --> HTTP["Calls the same<br/>POST /query API"]
        HTTP --> METRICS["DeepEval metrics<br/>+ correctness / abstention"]
        METRICS --> POLICY["Policy quality gates<br/>coverage · consistency · thresholds"]
        POLICY --> BASELINE["Baseline regression<br/>comparison"]
        BASELINE --> REPORT[("JSON evaluation report<br/>scores · findings · usage · status")]
    end

    ANSWER -. "actual answer + retrieved contexts" .-> METRICS

    classDef source fill:#17243a,stroke:#6f9cff,color:#f4f7fb,stroke-width:1.5px
    classDef app fill:#102b3a,stroke:#43d9e8,color:#f4f7fb,stroke-width:1.5px
    classDef model fill:#25203e,stroke:#a78bfa,color:#f4f7fb,stroke-width:1.5px
    classDef storage fill:#142d2a,stroke:#46d39a,color:#f4f7fb,stroke-width:2px
    classDef eval fill:#34291b,stroke:#ffca6a,color:#f4f7fb,stroke-width:1.5px
    classDef report fill:#142d2a,stroke:#46d39a,color:#f4f7fb,stroke-width:2px

    class FILES,QUESTION,DATASET source
    class API_DOC,API_QUERY,EXTRACT,SEARCH,CONTEXT,PROMPT,ANSWER,RUNNER,HTTP app
    class EMBED_DOC,EMBED_QUERY,GENERATE model
    class STORE storage
    class METRICS,POLICY,BASELINE eval
    class REPORT report
```

### How to read the diagram

- **Ingestion happens first:** `POST /documents` extracts and chunks the uploaded file, obtains an embedding for each chunk through OpenRouter, and stores the vectors and document metadata in PostgreSQL with pgvector.
- **A query uses the stored index:** `POST /query` embeds the question, runs a cosine-distance search against stored vectors, selects the top-k chunks, and sends the question plus those contexts to the configured OpenRouter chat model.
- **The API returns evidence as well as an answer:** the response includes the answer and retrieved contexts, along with latency, token counts, and optional estimated cost.
- **Evaluation exercises the real query path:** the runner submits each versioned dataset case through the same HTTP API. DeepEval evaluates the returned answer and context; additional policy checks assess correctness, abstention, retrieval coverage, judge consistency, and baseline regression.
- **The report records the run:** the JSON report preserves case-level results, metric details, policy findings, usage, and comparison status.

The evaluator is not inserted into the normal user request path. It is a separate workflow that tests the RAG application through its API.

## Project structure

```text
app/                 API, settings, database models, RAG and evaluation runner
alembic/             PostgreSQL schema migration
data/                knowledge base and 30 versioned evaluation cases with answerability metadata
tests/fixtures/      deterministic multi-document retrieval and judge-policy examples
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

The 30 cases in `data/evaluation_cases.jsonl` include input, expected answer, expected retrieval context, category, answerability, and expected answer polarity where applicable. The runner calls the running API and makes DeepEval judge calls through OpenRouter; those calls may incur charges. OpenRouter's OpenAI-compatible base URL supports the SDK clients used here for chat and embeddings. Check the [OpenRouter embeddings docs](https://openrouter.ai/docs/api_reference/embeddings) for available embedding models and the [quickstart](https://openrouter.ai/docs/quickstart) for API setup.

```powershell
# Record a new baseline at a path that does not already exist
uv run python -m app.evaluate --baseline --baseline-file reports/baseline-quality-v7.json
# Or in Docker, where uv is available in the app image:
docker compose exec app uv run --no-sync python -m app.evaluate --baseline --baseline-file reports/baseline-quality-v7.json

# Evaluate current behavior and compare against that baseline
docker compose exec app uv run --no-sync python -m app.evaluate --baseline-file reports/baseline-quality-v7.json --tolerance 0.05
```

The runner keeps Faithfulness, Answer Relevancy, Contextual Precision, and Contextual Recall, and adds G-Eval answer correctness plus two abstention checks. Answer Relevancy is a versioned G-Eval metric that receives the case's `answerability` metadata; it evaluates direct responses for answerable questions and source-specific absence explanations for unanswerable questions. A generic refusal does not automatically receive full relevance. Contextual Precision uses a versioned RAG-specific template that judges whether a whole retrieved node contains answer-bearing evidence, even when it also contains unrelated text. Thresholds and raw metric results are unchanged. Correctness and grounding are separate report dimensions: a Faithfulness failure reports `grounding_status: "unsupported"` and independently fails Faithfulness; it does not rewrite the answer-correctness class. `answerability` and expected yes/no polarity are explicit dataset metadata. Optional `required_facts` and `forbidden_claims` metadata support deterministic normalized phrase checks. These lexical checks accept aliases for required facts but do not understand arbitrary paraphrases, so the G-Eval result remains necessary for semantic correctness.

Correctness classification uses the G-Eval execution status, numeric score, and pass state. A completed passing score is classified as `correct`; free-text rationale wording cannot downgrade it or independently create a blocking inconsistency. The rationale remains in the report for review. A zero score is `incorrect`; a below-threshold nonzero score may be classified as `partially_correct` when the rationale describes incompleteness, otherwise it remains `needs_adjudication`. A score/pass disagreement is a judge error. The score alone cannot reliably separate partial from incorrect answers. Dataset polarity validation is deterministic when the response has a recognizable yes/no stance; an indeterminate stance is reported rather than treated as proof. For unanswerable cases, both abstention behavior and source-absence communication must pass. For answerable cases, an abstention behavior failure blocks the gate; source-absence communication is not applicable.

Reports preserve expected and actual answers, expected context, actual retrieved context, per-case retrieval coverage, each metric score/status/reason, answer correctness classification, abstention checks, judge configuration, execution errors, and an evaluation policy/DeepEval version. Judge usage is collected at the HTTPX boundary per observed request attempt; missing, malformed, failed, or unattributed attempts remain visible and make accounting incomplete.

The gate remains strict and is evaluated per case. `passed` is true only when every applicable metric passes, correctness classification and deterministic constraints pass, applicable abstention checks pass, no judge execution errors exist, no confirmed or suspected judge inconsistency remains unresolved, and (for normal runs) aggregate and case-level baseline comparison passes. `insufficient_evidence` findings remain in reports with `status: "diagnostic_only"`; they mean the heuristic could not establish a contradiction, not that the metric passed. `legitimate_metric_failure` findings remain separately visible. Both categories are non-blocking for `judge_consistency_passed`, but any underlying failed metric independently blocks through `metric_thresholds_passed`. Aggregate means never override case failures. Case-level comparison checks each stable case/metric, newly failing metrics, material score drops, and missing or introduced IDs. CLI exit codes remain 0 for pass, 1 for a quality/regression failure, and 2 when the runner itself cannot complete.

The answer-correctness, answer-relevancy, and abstention checks use the configured DeepEval judge model, so they remain model-based and can disagree with the reference. Rationale-only claims do not override a passing structured answer-correctness result; the original score and rationale remain available in the report. Judge-rationale inconsistency detection for failed results remains heuristic: it cannot detect every judge contradiction. Confirmed and suspected findings block the gate and are not proof that the judge is wrong; insufficient-evidence findings are diagnostic-only. Dataset polarity, answerability, and fact metadata are reviewed inputs, not inferred labels. Per-case reports include `required_facts` and `forbidden_claims` when present in the dataset.

Keep each dataset question and its expected answer at the same scope. If an expected answer includes an additional fact, ask for that fact in the question and include it in `required_facts` when it is mandatory. The `missed-fee` expected answer checks the requested fee amount only; the handbook's year-end timing remains in the expected evidence but is not required output because the question does not ask when the fee applies. The answer-generation prompt now directs the model to state when the supplied source explicitly says a requested detail is not listed, while answering supported negative yes/no facts directly. It still instructs the model not to guess. This prompt cannot guarantee semantic correctness.

Contextual Precision remains a weak ranking signal when retrieval returns only one node. With `CHUNK_SIZE=900` (words) and 120-word overlap, the current 455-word handbook is stored as one chunk, so the metric cannot compare the ranking of multiple nodes for these questions. Its custom rubric can still judge whether that node contains evidence for the expected answer. No retrieval redesign is implied by this limitation.

Inconsistency detection uses conservative text and metadata heuristics to flag some cases where a failed metric rationale itself describes a direct/relevant answer, where a negative-polarity rationale calls a matching answer contradictory, or where Contextual Precision calls an answer-bearing expected passage irrelevant. `confirmed_inconsistency` and `suspected_inconsistency` findings require adjudication and block the judge-consistency check. `insufficient_evidence` is diagnostic-only because the heuristic did not establish a contradiction; `legitimate_metric_failure` identifies a recognized metric failure. Neither non-blocking category changes the metric result: failed metrics still block independently. Findings preserve raw scores and rationales, and other contradictions can be missed or findings can be false positives.

Evaluation policy version 7 separates blocking judge inconsistencies from diagnostic-only insufficient evidence. Reports record the policy and metric-definition versions, and baseline validation rejects reports produced under a different policy. The existing `reports/baseline-quality-v6.json` is preserved but incompatible with v7 and cannot be used for regression comparison. Use a new path such as `reports/baseline-quality-v7.json` only when you explicitly authorize creation of a v7 baseline; this task does not create one. The v5 baseline is also incompatible.

Each metric result has `status: "completed"` with a numeric score, `status: "error"` with a `null` score and error details, or `status: "not_applicable"` with a `null` score and `null` pass state. When a case has no retrieved contexts, Faithfulness and Contextual Precision are not run because there is no retrieved evidence to assess. They are not counted in the numeric mean or denominator and do not count as passes. A metric with no applicable results cannot satisfy its threshold. For non-empty retrieval, Contextual Precision requires one judge verdict per retrieved context; a count mismatch is reported as a metric execution error without calculating a score. The CLI prints `METRIC ERROR` separately from `THRESHOLD FAIL` so provider and integration errors are easy to distinguish from evaluated quality failures. Metric means omit errored and not-applicable results; `metric_execution_statuses` reports the completed, error, threshold-failure, not-applicable, missing, applicability-denominator, and mean-denominator counts. Any applicable metric execution error still fails the gate. If pricing is unset, estimated cost stays `null`.

Retrieval coverage is a separate deterministic gate check. Each answerable case must have at least one retrieved context; an empty list fails even if other metrics score well. An empty result for a genuinely unanswerable case is not a coverage failure. Its abstention and source-absence communication checks still run, and Contextual Recall remains evaluated against the expected context when one is provided. The report lists each case's answerability, actual context count, status, and reason, plus failed cases in `retrieval_coverage.failed_cases`.

The preflight execution plan reports an upper bound of 181 `metric.measure()` calls for the 30-case dataset, assuming retrieval contexts are present. After evaluation, `actual_total_metric_measure_calls`, per-metric actual call counts, and runtime-skipped case IDs show the observed count. These counts are not provider request counts.

Run a provider-free plan before an evaluation with `uv run python -m app.preflight`. This command validates and hashes the dataset and prints the applicable measurement plan. It does not import DeepEval, initialize a model client, contact the application, or write reports/baselines. DeepEval telemetry is opted out by default before its imports with `DEEPEVAL_TELEMETRY_OPT_OUT=true`; keep this setting in `.env` for local runs.

Evaluation reports separate `application_usage` from `judge_usage`. Judge usage records one HTTPX attempt at the provider client boundary, with case/metric attribution when the context is available, HTTP status, response receipt, tokens, returned model, provider route, and provider-reported cost when present. A request without metric context is retained as unattributed and makes accounting incomplete. Failed attempts without usage are not counted as zero. `application_estimated_cost_usd` estimates from successful query responses; application provider retries/failures are not exposed by the API response, so application attempt accounting remains incomplete. `judge_estimated_cost_usd` uses configured token prices only when all attempts have usage and the returned model matches the requested model. `judge_provider_reported_cost_usd` is kept separate. The legacy `estimated_cost_usd` total is null while application attempt accounting is incomplete; `total_estimated_cost_usd` can show an explicitly partial sum with `estimated_cost_status: "partial"`. Partial token totals are marked in the respective accounting status; incomplete accounting produces `cost_accounting_warnings` and does not affect metric scores or the quality gate. HTTPX attempts are not necessarily provider billing events, and provider retries/routing behavior can still vary.

Baseline creation refuses an existing `--baseline-file` and writes a baseline only after reporting completes and the quality gate passes. A failed baseline run can still write its run report, exits 1, and leaves the baseline path untouched. `--output` and `--baseline-file` must resolve to distinct paths; a collision is rejected before evaluation starts. For a normal comparison run, the completed evaluation report is written first. If the baseline is missing, malformed, or incompatible, the report remains available at `--output`, the existing baseline is unchanged, and the command exits 2 because comparison did not complete. `--tolerance` must be finite and nonnegative; invalid values fail before evaluation starts. Baseline comparison also requires matching policy/DeepEval versions, thresholds, model configuration, and dataset hash. Retrieval mode is allowed to differ for the normal-versus-degraded demo.

Evaluation reports can contain document text in expected and retrieved contexts, plus upstream exception messages. Avoid putting credentials, private keys, or other secrets in evaluation documents or prompts. The runner does not intentionally include API keys in reports, but provider exception text is retained for diagnosis.

Use these repeatable commands from the repository root:

```powershell
# Baseline: use a new path; regression_passed is null
docker compose exec app uv run --no-sync python -m app.evaluate --baseline --baseline-file reports/baseline-quality-v7.json

# Normal run: metric thresholds and regression comparison both apply
docker compose exec app uv run --no-sync python -m app.evaluate --baseline-file reports/baseline-quality-v7.json --tolerance 0.05
```

The automated suite covers API validation and document operations, mocked ingestion, extraction/chunking/retrieval/cost behavior, dataset validation, configured metric errors, correctness/abstention policy, inconsistency categories, report serialization, baseline and case-level regression gates, client reuse, and HTTP errors. Offline policy fixtures do not calibrate live judge reliability. The optional PostgreSQL integration tests verify pgvector/HNSW setup and run the production cosine retrieval query against deterministic vectors, checking ranking and top-k without OpenRouter.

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
