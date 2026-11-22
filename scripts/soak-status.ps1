param(
    [string]$RunDir
)
if (-not $RunDir) { Write-Host "Usage: soak-status.ps1 -RunDir <path>"; exit 1 }
$metaPath = Join-Path $RunDir "meta.json"
if (-not (Test-Path $metaPath)) { Write-Host "No meta.json in $RunDir"; exit 1 }
$meta = Get-Content $metaPath | ConvertFrom-Json
$csvPath = Join-Path $RunDir "samples.csv"
$samples = 0
if (Test-Path $csvPath) { $samples = (Get-Content $csvPath).Count - 1 }
Write-Host "Run ID: $($meta.run_id)"
Write-Host "Started UTC: $($meta.started_utc)"
Write-Host "Elapsed hours: $($meta.elapsed_hours)"
Write-Host "Duration target hours: $($meta.duration_hours)"
Write-Host "Samples: $samples"
Write-Host "Restarts: $($meta.restarts)"
Write-Host "Errors: $($meta.errors)"
Write-Host "Monitoring gap: $($meta.monitoring_gap)"
Write-Host "Self-test: $($meta.self_test)"
Write-Host "Verdict: $($meta.verdict)"
