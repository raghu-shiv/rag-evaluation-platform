# YouTube demonstration sequence

Run these commands from `rag-evaluation-platform` in PowerShell. Set a valid OpenRouter key in `.env` first; ingestion, query answers, and DeepEval judge scoring call OpenRouter.

## 1. Start the application

```powershell
Copy-Item .env.example .env
notepad .env
# Set OPENROUTER_API_KEY, save, and close Notepad.
docker compose up --build -d
docker compose ps
for ($i = 0; $i -lt 30; $i++) {
  try { Invoke-RestMethod http://localhost:8000/health; break }
  catch { if ($i -eq 29) { throw }; Start-Sleep -Seconds 2 }
}
```

## 2. Upload documents

```powershell
curl.exe -F "file=@data/knowledge_base.txt" http://localhost:8000/documents
Invoke-RestMethod http://localhost:8000/documents | ConvertTo-Json -Depth 5
```

To show PDF support, upload any text-based PDF with the same `curl.exe -F "file=@C:\path\to\handbook.pdf" ...` form.

## 3. Ask a question

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType 'application/json' -Body '{"question":"How many volunteer hours must each plot household contribute?","top_k":4}' | ConvertTo-Json -Depth 8
```

Point out the answer, retrieved contexts, cosine scores, timing fields, and token counts. `estimated_cost_usd` is null until both price settings are supplied.

## 4. Run the baseline evaluation

```powershell
# Safe, provider-free check of dataset and expected metric.measure() plan.
uv run python -m app.preflight

# Use an explicit path that does not already exist; baselines are never overwritten.
docker compose exec app uv run --no-sync python -m app.evaluate --baseline --baseline-file reports/baseline-quality-v7.json
```

This runs all 30 cases through the real API. It evaluates the four existing metrics, answer correctness, answerability behavior, and (for the unanswerable barrel-volume case) source-absence communication. The configured OpenRouter chat model serves as the judge. Baseline `regression_passed` is null; `passed` reflects all quality-gate checks.

The baseline file is written only if reporting completes and `passed` is true. A failed quality run exits 1 and leaves the baseline path untouched. Tolerance must be finite and nonnegative. A baseline must match dataset hash, model and metric configuration, thresholds, evaluation policy, and DeepEval version; retrieval mode may differ for this demonstration.

Keep the report output path separate from the baseline path. The CLI rejects paths that resolve to the same location before sending evaluation requests. For normal comparison runs, the completed evaluation report is saved before the baseline is read and validated. If comparison fails because the baseline is missing, malformed, or incompatible, the run report remains at the requested `--output` path, the baseline is left unchanged, and the command exits 2. A quality failure after a successful comparison exits 1.

Before requests begin, the runner logs a preflight upper bound of 181 `metric.measure()` calls for this dataset, assuming retrieval contexts are present. The report also records actual calls and runtime-skipped case IDs. Empty retrieval skips Faithfulness and Contextual Precision; these counts are not provider request counts.

Answer Relevancy uses versioned G-Eval criteria and receives each case's answerability metadata. It treats directly responsive negative answers as relevant, and treats a source-specific explanation of missing information as relevant for unanswerable cases; a generic refusal does not automatically receive full relevance. Contextual Precision uses a versioned RAG-specific template for answer-bearing nodes. Neither metric alters scores after measurement, lowers thresholds, or converts failures into passes. Judge output can still be inconsistent, so review the preserved score and rationale in the report.

Keep each question and expected answer at the same scope. Questions that ask for dates plus availability policy, both prohibited materials, or parking plus bicycle facilities have matching expected facts and deterministic requirements. For the unanswerable barrel-volume case, the answer prompt now asks the model to explain that the supplied handbook does not specify a detail when the context explicitly says it is absent; it still forbids guessing. This is a prompt instruction, not a guarantee of model behavior.

## 5. View metric results

```powershell
Get-Content reports/baseline-quality-v7.json | ConvertFrom-Json | Select-Object run_id,metric_thresholds_passed,regression_passed,passed,metric_means,metric_execution_statuses,quality_gate,evaluation_metadata | ConvertTo-Json -Depth 8
```

Each case includes expected and actual answers, expected and retrieved contexts, answerability/polarity, separate correctness and grounding status, deterministic validation, abstention results, and metric scores/reasons. `confirmed_inconsistency` and `suspected_inconsistency` block the gate and require adjudication. `insufficient_evidence` remains visible as a diagnostic, not proof of contradiction, and `legitimate_metric_failure` remains distinct. Any failed metric still independently blocks `passed`. Review `application_usage`, `judge_usage`, `application_estimated_cost_usd`, `judge_estimated_cost_usd`, and `judge_provider_reported_cost_usd` separately. Missing usage is null and marked incomplete; it never changes metric results or the quality gate. Application retries/failures are not currently visible in query response usage, so the overall estimated total remains partial.

Judge-rationale contradiction detection uses conservative heuristics for explicit relevance/contradiction language and answer-bearing context. Confirmed and suspected findings require adjudication; insufficient evidence is diagnostic-only, while recognized legitimate metric failures remain separately reported. Original metric results are not changed, and missed contradictions or false positives remain possible. Reports may contain retrieved document text and upstream exception messages; keep secrets out of evaluation documents and prompts. Dataset `required_facts` and `forbidden_claims` metadata are included in per-case reports when supplied.

The handbook is about 455 words. With `CHUNK_SIZE=900` words, it is stored as one chunk. Contextual Precision then has a single retrieved node to judge and provides little ranking evidence, even though that node contains the relevant facts. Its rubric checks the whole node for answer-bearing evidence but cannot compare rankings when there is only one node. This demo documents that limitation without altering retrieval or metric scores.

Evaluation policy version 7 includes the v6 evaluation behavior and separates judge inconsistency findings from diagnostic uncertainty. Confirmed and suspected inconsistencies block the judge-consistency check and require adjudication. Insufficient-evidence findings remain visible with `status: "diagnostic_only"` and do not block that check because they do not establish a contradiction. Legitimate metric failures are also non-blocking for judge consistency. Failed metrics still independently fail `metric_thresholds_passed`, so no finding category converts a metric failure into a pass. The existing `reports/baseline-quality-v6.json` is preserved but incompatible with v7; use a new `reports/baseline-quality-v7.json` path only after intentionally authorizing a v7 baseline. This task does not create one.

When retrieval is empty, Faithfulness and Contextual Precision are recorded as `not_applicable` with null scores and are omitted from metric means and denominators. A metric with no applicable results cannot satisfy its threshold. With non-empty retrieval, Contextual Precision requires one judge verdict for each retrieved node; a count mismatch is recorded as an execution error without calculating a score. Every answerable case must have at least one retrieved context, so successful empty retrieval fails the quality gate. Empty retrieval for an unanswerable case does not fail answerable-only coverage; its abstention and source-absence checks remain active, as does Contextual Recall when expected context is provided.

## 6. Introduce retrieval degradation

Compose passes `RETRIEVAL_MODE` into the application. Restart only the API service with retrieval deliberately disabled:

```powershell
$env:RETRIEVAL_MODE = 'degraded'
docker compose up -d --force-recreate app
for ($i = 0; $i -lt 30; $i++) {
  try { Invoke-RestMethod http://localhost:8000/health; break }
  catch { if ($i -eq 29) { throw }; Start-Sleep -Seconds 2 }
}
```

Ask the same question again. The API now returns an empty `contexts` array and instructs the LLM to answer without retrieved evidence.

## 7. Detect the regression

```powershell
docker compose exec app uv run --no-sync python -m app.evaluate --baseline-file reports/baseline-quality-v7.json --tolerance 0.05
$LASTEXITCODE
```

The runner should exit nonzero for metric threshold failures, deterministic answer constraint failures, answerable-case retrieval-coverage failures, correctness or abstention failures, judge errors, confirmed or suspected judge inconsistencies, aggregate metric regressions, newly failing case/metric pairs, or material case-level score drops. Insufficient-evidence diagnostics do not independently fail judge consistency; a related failed metric still fails its own threshold check. Inspect `retrieval_coverage` and `regression_comparison.case_level` for per-case details. Empty contexts cannot produce a misleading passing Faithfulness or Contextual Precision score; empty retrieval for answerable cases independently fails coverage.

## 8. Review latency and cost, then restore

```powershell
$latest = Get-ChildItem reports/evaluation-*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$report = Get-Content $latest.FullName | ConvertFrom-Json
$report.latency_ms | ConvertTo-Json -Depth 5
$report.token_usage | ConvertTo-Json
$report.estimated_cost_usd
$report.application_usage | ConvertTo-Json -Depth 6
$report.judge_usage | ConvertTo-Json -Depth 8
$report.cost_accounting_warnings
$env:RETRIEVAL_MODE = 'normal'
docker compose up -d --force-recreate app
for ($i = 0; $i -lt 30; $i++) {
  try { Invoke-RestMethod http://localhost:8000/health; break }
  catch { if ($i -eq 29) { throw }; Start-Sleep -Seconds 2 }
}
```

## Clean up

```powershell
docker compose down
```
