param(
    [string]$RunDir
)

if (-not $RunDir) { Write-Host "Usage: soak-status.ps1 -RunDir <path>"; exit 1 }
$metaPath = Join-Path $RunDir "meta.json"
if (-not (Test-Path $metaPath)) { Write-Host "No meta.json in $RunDir"; exit 1 }

$meta = Get-Content $metaPath -Raw | ConvertFrom-Json
$csvPath = Join-Path $RunDir "samples.csv"
$requestsPath = Join-Path $RunDir "requests.jsonl"

$samples = 0
if (Test-Path $csvPath) { $samples = [Math]::Max(0, (Get-Content $csvPath).Count - 1) }
$requests = 0
if (Test-Path $requestsPath) { $requests = (Get-Content $requestsPath).Count }

Write-Host "Run ID: $($meta.run_id)"
Write-Host "Started UTC: $($meta.started_utc)"
Write-Host "Ended UTC: $($meta.ended_utc)"
Write-Host "Elapsed seconds: $($meta.elapsed_seconds)"
Write-Host "Duration target seconds: $($meta.duration_seconds)"
Write-Host "Sample interval seconds: $($meta.sample_interval_sec)"
Write-Host "Server PID: $($meta.server_pid)"
Write-Host "Instance ID: $($meta.instance_id)"
Write-Host "Samples (file): $samples"
Write-Host "Requests (file): $requests"
Write-Host "Request failures: $($meta.request_failures)"
Write-Host "Inference error delta: $($meta.inference_error_delta)"
Write-Host "Monitoring gap: $($meta.monitoring_gap)"
Write-Host "Stop reason: $($meta.stop_reason)"
Write-Host "Final backend status: $($meta.final_backend_status)"
Write-Host "Final model loaded: $($meta.final_model_loaded)"
Write-Host "Self-test: $($meta.self_test)"
Write-Host "Verdict: $($meta.verdict)"
if ($meta.failure) { Write-Host "Failure: $($meta.failure)" }
