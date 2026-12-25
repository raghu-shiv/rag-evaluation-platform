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
docker compose exec app uv run --no-sync python -m app.evaluate --baseline
```

This runs all 30 cases through the real API and evaluates four DeepEval metrics. It writes `reports/baseline.json`. The configured OpenRouter chat model also serves as the DeepEval judge and still reports threshold status for the baseline.

## 5. View metric results

```powershell
Get-Content reports/baseline.json | ConvertFrom-Json | Select-Object run_id,passed,metric_means,latency_ms,token_usage,estimated_cost_usd | ConvertTo-Json -Depth 8
```

Detailed results and reasons are in each entry under `cases[].metrics`. The JSON output includes per-case timing and tokens.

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
docker compose exec app uv run --no-sync python -m app.evaluate --tolerance 0.05
$LASTEXITCODE
```

The runner should exit nonzero when metric thresholds fail or average metrics regress past tolerance. Inspect the generated `reports/evaluation-*.json` for failed case IDs, metric reasons, baseline run ID, and metric deltas. LLM judge variability means exact numeric scores can vary; the deliberately empty contexts produce the retrieval regression signal.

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
