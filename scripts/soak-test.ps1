param(
    [string]$ApiBaseUrl = "http://127.0.0.1:8080",
    [string]$ModelId = "",
    [double]$DurationHours = 80,
    [int]$SampleIntervalSec = 60,
    [string]$RequestMixFile = "",
    [string]$OutputDir = "soak-output",
    [string]$RunId = "",
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"
if (-not $RunId) {
    $RunId = [guid]::NewGuid().ToString()
}
$started = (Get-Date).ToUniversalTime()
$runDir = Join-Path $OutputDir $RunId
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$meta = @{
    run_id = $RunId
    started_utc = $started.ToString("o")
    duration_hours = $DurationHours
    sample_interval_sec = $SampleIntervalSec
    self_test = [bool]$SelfTest
    verdict = "RUNNING"
}
$meta | ConvertTo-Json | Set-Content (Join-Path $runDir "meta.json")

$maxSamples = [int]($DurationHours * 3600 / $SampleIntervalSec)
if ($SelfTest) { $maxSamples = 5; $meta.self_test = $true; $meta | ConvertTo-Json | Set-Content (Join-Path $runDir "meta.json") }

$csv = Join-Path $runDir "samples.csv"
"timestamp_utc,run_id,elapsed_hours,http_ok,working_set_bytes,private_bytes,handles,threads,sys_avail_bytes,restarts,errors" | Set-Content $csv

$prevPid = $null
$prevStart = $null
$prevInstance = $null
$restarts = 0
$errors = 0
$monitoringGap = $false
$lastSample = $started

for ($i = 0; $i -lt $maxSamples; $i++) {
    Start-Sleep -Seconds $SampleIntervalSec
    $now = (Get-Date).ToUniversalTime()
    $elapsed = ($now - $started).TotalHours
    $httpOk = $false
    $ws = 0; $priv = 0; $handles = 0; $threads = 0; $sysAvail = 0
    try {
        $status = Invoke-RestMethod -Uri "$ApiBaseUrl/api/status" -TimeoutSec 10
        $httpOk = $true
        if ($status.process) {
            $ws = $status.process.working_set_bytes
            $priv = $status.process.private_bytes
        }
        if ($status.instance_id) {
            if ($prevInstance -and $prevInstance -ne $status.instance_id) { $restarts++ }
            $prevInstance = $status.instance_id
        }
    } catch {
        $errors++
        $monitoringGap = $true
    }
    try {
        $proc = Get-Process -Name "zoe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($proc) {
            if ($prevPid -and ($prevPid -ne $proc.Id -or $prevStart -ne $proc.StartTime)) { $restarts++ }
            $prevPid = $proc.Id
            $prevStart = $proc.StartTime
            $handles = $proc.HandleCount
            $threads = $proc.Threads.Count
            $ws = $proc.WorkingSet64
            $priv = $proc.PrivateMemorySize64
        }
    } catch {}
    try {
        $os = Get-CimInstance Win32_OperatingSystem
        $sysAvail = $os.FreePhysicalMemory * 1024
    } catch {}
    "$($now.ToString('o')),$RunId,$([math]::Round($elapsed,4)),$httpOk,$ws,$priv,$handles,$threads,$sysAvail,$restarts,$errors" | Add-Content $csv
    $lastSample = $now
    # monitoring gap check: if sample interval exceeded tolerance (2x)
    $gap = ($now - $lastSample).TotalSeconds
    if ($gap -gt ($SampleIntervalSec * 2)) { $monitoringGap = $true }
}

# Verdict
$verdict = "COMPLETED_UNVERIFIED"
if ($SelfTest) { $verdict = "HARNESS_SELFTEST" }
if ($restarts -gt 0 -or $monitoringGap) { $verdict = "INTERRUPTED" }
if ($elapsed -lt $DurationHours) { $verdict = "INTERRUPTED" }

$meta.verdict = $verdict
$meta.ended_utc = (Get-Date).ToUniversalTime().ToString("o")
$meta.elapsed_hours = [math]::Round(($lastSample - $started).TotalHours, 4)
$meta.restarts = $restarts
$meta.errors = $errors
$meta.monitoring_gap = $monitoringGap
$meta | ConvertTo-Json | Set-Content (Join-Path $runDir "meta.json")
Write-Host "Run $RunId finished: $verdict"
