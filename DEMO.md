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
# Use an explicit path that does not already exist; baselines are never overwritten.
docker compose exec app uv run --no-sync python -m app.evaluate --baseline --baseline-file reports/baseline-quality-v5.json
```

This runs all 30 cases through the real API. It evaluates the four existing metrics, answer correctness, answerability behavior, and (for the unanswerable barrel-volume case) source-absence communication. The configured OpenRouter chat model serves as the judge. Baseline `regression_passed` is null; `passed` reflects all quality-gate checks.

The baseline file is written only if reporting completes and `passed` is true. A failed quality run exits 1 and leaves the baseline path untouched. Tolerance must be finite and nonnegative. A baseline must match dataset hash, model and metric configuration, thresholds, evaluation policy, and DeepEval version; retrieval mode may differ for this demonstration.

Keep the report output path separate from the baseline path. The CLI rejects paths that resolve to the same location before sending evaluation requests. For normal comparison runs, the completed evaluation report is saved before the baseline is read and validated. If comparison fails because the baseline is missing, malformed, or incompatible, the run report remains at the requested `--output` path, the baseline is left unchanged, and the command exits 2. A quality failure after a successful comparison exits 1.

Before requests begin, the runner logs an execution plan with applicable `metric.measure()` counts and skipped case IDs. For this dataset the expected count is 181. This is not a count of provider requests.

Answer Relevancy and Contextual Precision use versioned RAG-specific DeepEval templates. They explicitly treat directly responsive negative answers, compound-question answers, source-absence explanations, and answer-bearing nodes as relevant. The templates do not alter scores after measurement, lower thresholds, or convert failures into passes. Judge output can still be inconsistent, so review the preserved score and rationale in the report.

Keep each question and expected answer at the same scope. Questions that ask for dates plus availability policy, both prohibited materials, or parking plus bicycle facilities have matching expected facts and deterministic requirements. For the unanswerable barrel-volume case, the answer prompt now asks the model to explain that the supplied handbook does not specify a detail when the context explicitly says it is absent; it still forbids guessing. This is a prompt instruction, not a guarantee of model behavior.

## 5. View metric results

```powershell
Get-Content reports/baseline-quality-v5.json | ConvertFrom-Json | Select-Object run_id,metric_thresholds_passed,regression_passed,passed,metric_means,metric_execution_statuses,quality_gate,evaluation_metadata | ConvertTo-Json -Depth 8
```

Each case includes expected and actual answers, expected and retrieved contexts, answerability/polarity, separate correctness and grounding status, deterministic validation, abstention results, and metric scores/reasons. Unresolved suspected judge inconsistencies block `passed`; legitimate relevancy penalties remain metric failures. Judge token usage and judge cost remain null.

Judge-rationale contradiction detection uses conservative heuristics for explicit relevance/contradiction language and answer-bearing context. Findings require adjudication; original metric results are not changed, and missed contradictions or false positives remain possible. Reports may contain retrieved document text and upstream exception messages; keep secrets out of evaluation documents and prompts. Dataset `required_facts` and `forbidden_claims` metadata are included in per-case reports when supplied.

The handbook is about 455 words. With `CHUNK_SIZE=900` words, it is stored as one chunk. Contextual Precision then has a single retrieved node to judge and provides little ranking evidence, even though that node contains the relevant facts. Its rubric checks the whole node for answer-bearing evidence but cannot compare rankings when there is only one node. This demo documents that limitation without altering retrieval or metric scores.

The metric templates are part of evaluation policy version 4. Reports record their versions, and baseline validation rejects reports produced under older policies. Use the new `reports/baseline-quality-v5.json` path for a baseline under this policy; existing baseline files are left untouched.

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
docker compose exec app uv run --no-sync python -m app.evaluate --baseline-file reports/baseline-quality-v5.json --tolerance 0.05
$LASTEXITCODE
```

The runner should exit nonzero for metric threshold failures, deterministic answer constraint failures, correctness or abstention failures, judge errors, unresolved judge inconsistencies, aggregate metric regressions, newly failing case/metric pairs, or material case-level score drops. Inspect `regression_comparison.case_level` for per-case details. The intentionally empty contexts exercise both quality and regression checks.

## 8. Review latency and cost, then restore

```powershell
$latest = Get-ChildItem reports/evaluation-*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$report = Get-Content $latest.FullName | ConvertFrom-Json
$report.latency_ms | ConvertTo-Json -Depth 5
$report.token_usage | ConvertTo-Json
$report.estimated_cost_usd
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
