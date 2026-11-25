param(
    [string]$ApiBaseUrl = "http://127.0.0.1:8080",
    [string]$ModelId = "qwen2.5-0.5b-instruct",
    [int]$DurationSeconds = 3600,
    [int]$SampleIntervalSec = 10,
    [string]$OutputDir = "soak-output",
    [string]$RunId = "",
    [string]$ServerExe = "",
    [int]$ContextLength = 0,
    [switch]$SelfTest
)

# Phase 3 soak harness.
#
# A verification soak must run for exactly 3600 seconds against exactly one
# server process. The harness uses a monotonic Stopwatch (not wall-clock
# arithmetic), verifies the PID and instance_id on every sample, sends one
# request at a time, and records both a 10-second resource sample and a
# structured per-request log. `-SelfTest` is a short harness check and is never
# counted as a stability run.
#
# `-ContextLength` sets the documented `ZOE_CONTEXT_LENGTH` runtime override on
# the server this harness launches. 0 keeps the model's trained context. The
# model file and persisted execution map are never modified.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

if ($SelfTest) {
    if ($DurationSeconds -eq 3600) { $DurationSeconds = 60 }
    if ($SampleIntervalSec -eq 10) { $SampleIntervalSec = 2 }
} elseif ($DurationSeconds -ne 3600) {
    throw "A verification soak must run for exactly 3600 seconds (got $DurationSeconds). Use -SelfTest for a short harness check."
}
if ($SampleIntervalSec -le 0) { throw "SampleIntervalSec must be positive." }
if ($ContextLength -ne 0 -and ($ContextLength -lt 128 -or $ContextLength -gt 32768)) {
    throw "ContextLength must be 0 (model default) or between 128 and 32768 (got $ContextLength)."
}
if ($ContextLength -ne 0 -and -not $ServerExe) {
    throw "ContextLength requires -ServerExe: the harness must launch the server to set ZOE_CONTEXT_LENGTH."
}
if (-not $RunId) {
    $RunId = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") + "-" + ([guid]::NewGuid().ToString("N").Substring(0, 8))
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$runDir = Join-Path $OutputDir $RunId
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$runDir = (Resolve-Path $runDir).Path
$samplesCsv = Join-Path $runDir "samples.csv"
$requestsJsonl = Join-Path $runDir "requests.jsonl"
$metaPath = Join-Path $runDir "meta.json"
$summaryPath = Join-Path $runDir "summary.json"

$startedUtc = (Get-Date).ToUniversalTime()
$meta = [ordered]@{
    run_id             = $RunId
    started_utc        = $startedUtc.ToString("o")
    duration_seconds   = $DurationSeconds
    sample_interval_sec = $SampleIntervalSec
    self_test          = [bool]$SelfTest
    api_base_url       = $ApiBaseUrl
    model_id           = $ModelId
    server_exe         = $ServerExe
    context_length_requested = $ContextLength
    context_length     = $null
    server_pid         = $null
    instance_id        = $null
    verdict            = "RUNNING"
}
$meta | ConvertTo-Json | Set-Content -Path $metaPath -Encoding UTF8

function Fail-Harness {
    param([string]$Message)
    Write-Host "HARNESS FAILURE: $Message" -ForegroundColor Red
    $meta.verdict = if ($SelfTest) { "HARNESS_SELFTEST_FAIL" } else { "FAIL" }
    $meta.ended_utc = (Get-Date).ToUniversalTime().ToString("o")
    $meta.failure = $Message
    $meta | ConvertTo-Json | Set-Content -Path $metaPath -Encoding UTF8
    exit 1
}

$serverProcess = $null
if ($ServerExe) {
    if (-not (Test-Path $ServerExe)) { Fail-Harness "Server executable not found: $ServerExe" }
    $exePath = (Resolve-Path $ServerExe).Path
    $serverStdout = Join-Path $runDir "server.stdout.log"
    $serverStderr = Join-Path $runDir "server.stderr.log"
    $previousContextEnv = $env:ZOE_CONTEXT_LENGTH
    if ($ContextLength -gt 0) {
        $env:ZOE_CONTEXT_LENGTH = [string]$ContextLength
    } else {
        Remove-Item Env:ZOE_CONTEXT_LENGTH -ErrorAction SilentlyContinue
    }
    try {
        $serverProcess = Start-Process -FilePath $exePath `
            -ArgumentList "--headless" `
            -WorkingDirectory $repoRoot `
            -PassThru `
            -RedirectStandardOutput $serverStdout `
            -RedirectStandardError $serverStderr
    } finally {
        if ($null -ne $previousContextEnv) {
            $env:ZOE_CONTEXT_LENGTH = $previousContextEnv
        } else {
            Remove-Item Env:ZOE_CONTEXT_LENGTH -ErrorAction SilentlyContinue
        }
    }
    $meta.server_pid = $serverProcess.Id
    Write-Host "Started server PID $($serverProcess.Id): $exePath (context=$ContextLength)"
}

# Wait for the server to become healthy.
$health = $null
$healthDeadline = (Get-Date).AddSeconds(180)
while ((Get-Date) -lt $healthDeadline) {
    if ($serverProcess -and $serverProcess.HasExited) {
        Fail-Harness "Server exited during startup with code $($serverProcess.ExitCode). See $runDir/server.stderr.log"
    }
    try {
        $health = Invoke-RestMethod -Uri "$ApiBaseUrl/health" -TimeoutSec 5
        break
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $health) { Fail-Harness "Server did not become healthy at $ApiBaseUrl within 180 seconds." }

$initialPid = [int]$health.pid
$initialInstance = [string]$health.instance_id
if ($initialPid -le 0) { Fail-Harness "Server /health did not report a valid pid." }
if ([string]::IsNullOrWhiteSpace($initialInstance)) { Fail-Harness "Server /health did not report an instance_id." }
if ($serverProcess -and $serverProcess.Id -ne $initialPid) {
    Fail-Harness "Started PID $($serverProcess.Id) but /health reports PID $initialPid."
}
$meta.server_pid = $initialPid
$meta.instance_id = $initialInstance
$meta | ConvertTo-Json | Set-Content -Path $metaPath -Encoding UTF8
Write-Host "Server identity: pid=$initialPid instance=$initialInstance"

# Ensure the single test-stage model is loaded. Loading is not part of the
# 3600-second measurement window; the stopwatch starts afterwards.
try {
    $status = Invoke-RestMethod -Uri "$ApiBaseUrl/api/status" -TimeoutSec 30
    if (-not $status.model_loaded) {
        Write-Host "Loading model '$ModelId'..."
        $escapedModel = [uri]::EscapeDataString($ModelId)
        $load = Invoke-RestMethod -Method Post `
            -Uri "$ApiBaseUrl/api/models/$escapedModel/load" `
            -ContentType "application/json" `
            -Body "{}" `
            -TimeoutSec 300
        if (-not $load.success) { Fail-Harness "Model load did not report success." }
    }
    $status = Invoke-RestMethod -Uri "$ApiBaseUrl/api/status" -TimeoutSec 30
    if (-not $status.model_loaded) { Fail-Harness "Model is not loaded after load request." }
    if ([string]$status.backend_status -ne "Ready") {
        Fail-Harness "Backend status is '$($status.backend_status)', expected Ready."
    }
    $loadedContext = [int]$status.model_runtime.context_length
    if ($loadedContext -le 0) { Fail-Harness "Loaded model did not report a context_length." }
    if ($ContextLength -gt 0 -and $loadedContext -ne $ContextLength) {
        Fail-Harness "Loaded context_length is $loadedContext, expected the requested $ContextLength."
    }
    $meta.context_length = $loadedContext
    $meta | ConvertTo-Json | Set-Content -Path $metaPath -Encoding UTF8
    Write-Host "Loaded context_length=$loadedContext"
} catch {
    Fail-Harness "Failed to prepare the model: $($_.Exception.Message)"
}

$startMetrics = Invoke-RestMethod -Uri "$ApiBaseUrl/metrics" -TimeoutSec 30
$inferenceErrorsAtStart = [int64]$startMetrics.metrics.inference_errors_total
$requestsAtStart = [int64]$startMetrics.metrics.inference_requests_total

$prompts = @(
    [pscustomobject]@{ id = "ocean"; text = "Reply with one short sentence about the ocean." },
    [pscustomobject]@{ id = "colors"; text = "Name three colors." },
    [pscustomobject]@{ id = "arithmetic"; text = "What is 7 plus 5? Answer with the number only." },
    [pscustomobject]@{ id = "greeting"; text = "Write a short friendly greeting." },
    [pscustomobject]@{ id = "sky"; text = "Explain in one sentence why the sky appears blue." },
    [pscustomobject]@{ id = "animals"; text = "List two animals." },
    [pscustomobject]@{ id = "french"; text = "Say hello in French." },
    [pscustomobject]@{ id = "capital"; text = "What is the capital of Japan? Answer with one word." }
)

$sampleHeaderWritten = $false
function Write-SampleRow {
    param($Row)
    if (-not $script:sampleHeaderWritten) {
        $Row | Export-Csv -Path $script:samplesCsv -NoTypeInformation -Encoding UTF8
        $script:sampleHeaderWritten = $true
    } else {
        $Row | Export-Csv -Path $script:samplesCsv -NoTypeInformation -Append -Encoding UTF8
    }
}

function Get-ZoeSample {
    param(
        [string]$BaseUrl,
        [int]$ExpectedPid,
        [string]$ExpectedInstance,
        [double]$ElapsedSeconds
    )
    $status = Invoke-RestMethod -Uri "$BaseUrl/api/status" -TimeoutSec 10
    $proc = Get-Process -Id $ExpectedPid -ErrorAction SilentlyContinue
    if (-not $proc) { throw "server process $ExpectedPid is not running" }

    $memory = $status.memory
    $runtime = $status.model_runtime
    [pscustomobject]@{
        timestamp_utc          = (Get-Date).ToUniversalTime().ToString("o")
        run_id                 = $script:RunId
        elapsed_seconds        = [math]::Round($ElapsedSeconds, 3)
        server_pid             = $ExpectedPid
        pid_matches            = ([int]$status.pid -eq $ExpectedPid)
        instance_id            = [string]$status.instance_id
        instance_matches       = ([string]$status.instance_id -eq $ExpectedInstance)
        backend_status         = [string]$status.backend_status
        model_loaded           = [bool]$status.model_loaded
        generating             = [bool]$status.generating
        process_working_set    = $(if ($memory) { [int64]$memory.process.working_set } else { 0 })
        process_private        = $(if ($memory) { [int64]$memory.process.private_usage } else { 0 })
        process_page_faults    = $(if ($memory) { [int64]$memory.process.page_fault_count } else { 0 })
        process_read_bytes     = $(if ($memory) { [int64]$memory.process.read_bytes } else { 0 })
        process_write_bytes    = $(if ($memory) { [int64]$memory.process.write_bytes } else { 0 })
        handles                = [int]$proc.HandleCount
        threads                = [int]$proc.Threads.Count
        sys_available_bytes    = $(if ($memory) { [int64]$memory.system.available_physical } else { 0 })
        memory_pressure        = $(if ($memory) { [string]$memory.pressure } else { "Unknown" })
        requests_total         = [int64]$status.metrics.inference_requests_total
        errors_total           = [int64]$status.metrics.inference_errors_total
        cancelled_total        = [int64]$status.metrics.cancelled_requests_total
        generated_tokens_total = [int64]$status.metrics.generated_tokens_total
        model_size_bytes       = $(if ($runtime) { [int64]$runtime.model_size_bytes } else { 0 })
        state_size_bytes       = $(if ($runtime) { [int64]$runtime.state_size_bytes } else { 0 })
        context_length         = $(if ($runtime) { [int64]$runtime.context_length } else { 0 })
    }
}

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$nextSampleMs = 0.0
$lastSampleMs = 0.0
$sampleCount = 0
$requestCount = 0
$requestFailures = 0
$monitoringGap = $false
$stopReason = "duration"
$lastSample = $null
$durationMs = [double]$DurationSeconds * 1000.0
$expectedContext = [int]$meta.context_length

function Invoke-DueSamples {
    param([double]$ElapsedMs)
    while ($ElapsedMs -ge $script:nextSampleMs) {
        try {
            $sample = Get-ZoeSample -BaseUrl $script:ApiBaseUrl `
                -ExpectedPid $script:initialPid `
                -ExpectedInstance $script:initialInstance `
                -ElapsedSeconds ($ElapsedMs / 1000.0)
            if (-not $sample.pid_matches -or -not $sample.instance_matches) {
                $script:monitoringGap = $true
                $script:stopReason = "restart"
            }
            if (-not $sample.model_loaded) {
                $script:monitoringGap = $true
                $script:stopReason = "model_unloaded"
            }
            if ($sample.backend_status -ne "Ready" -and $sample.backend_status -ne "Busy") {
                $script:monitoringGap = $true
                $script:stopReason = "backend_not_ready"
            }
            if ($script:expectedContext -gt 0 -and $sample.context_length -ne $script:expectedContext) {
                $script:monitoringGap = $true
                $script:stopReason = "context_changed"
            }
            Write-SampleRow $sample
            if ($script:sampleCount -gt 0) {
                $gapMs = $ElapsedMs - $script:lastSampleMs
                if ($gapMs -gt (2.0 * $SampleIntervalSec * 1000.0)) {
                    $script:monitoringGap = $true
                }
            }
            $script:lastSample = $sample
            $script:lastSampleMs = $ElapsedMs
            $script:sampleCount++
        } catch {
            $script:monitoringGap = $true
            $script:stopReason = "sample_failure"
            Write-Warning "Sampling failed: $($_.Exception.Message)"
            return
        }
        if ($script:stopReason -ne "duration") { return }
        $script:nextSampleMs += [double]$SampleIntervalSec * 1000.0
        $ElapsedMs = $script:stopwatch.Elapsed.TotalMilliseconds
    }
}

# One shared client keeps requests strictly sequential. The POST is started
# asynchronously so resource samples continue every interval while the server
# is generating.
$httpClient = [System.Net.Http.HttpClient]::new()
$httpClient.Timeout = [System.TimeSpan]::FromSeconds(180)

Write-Host "Starting workload: duration=${DurationSeconds}s sample_interval=${SampleIntervalSec}s"

while ($true) {
    $elapsedMs = $stopwatch.Elapsed.TotalMilliseconds
    if ($elapsedMs -ge $durationMs) { break }

    Invoke-DueSamples -ElapsedMs $elapsedMs
    if ($stopReason -ne "duration") { break }

    $prompt = $prompts[$requestCount % $prompts.Count]
    $temperature = if (($requestCount % 3) -eq 0) { 0.0 } else { 0.7 }
    $payloadObject = [ordered]@{
        model       = $ModelId
        messages    = @(@{ role = "user"; content = $prompt.text })
        max_tokens  = 32
        temperature = $temperature
        top_p       = 0.95
        top_k       = 40
        seed        = ($requestCount + 1)
        stream      = $false
    }
    $payload = $payloadObject | ConvertTo-Json -Depth 6 -Compress

    $requestStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $httpStatus = 0
    $promptTokens = 0
    $completionTokens = 0
    $finishReason = ""
    $errorText = ""
    try {
        $content = [System.Net.Http.StringContent]::new(
            $payload,
            [System.Text.Encoding]::UTF8,
            "application/json"
        )
        $task = $httpClient.PostAsync("$ApiBaseUrl/v1/chat/completions", $content)
        while (-not $task.IsCompleted) {
            Invoke-DueSamples -ElapsedMs $stopwatch.Elapsed.TotalMilliseconds
            if ($stopReason -ne "duration") {
                $httpClient.CancelPendingRequests()
                break
            }
            Start-Sleep -Milliseconds 100
        }
        if ($task.IsCompleted) {
            $response = $task.GetAwaiter().GetResult()
            $httpStatus = [int]$response.StatusCode
            $responseBody = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            if ($httpStatus -eq 200) {
                $json = $responseBody | ConvertFrom-Json
                $promptTokens = [int]$json.usage.prompt_tokens
                $completionTokens = [int]$json.usage.completion_tokens
                $finishReason = [string]$json.choices[0].finish_reason
            } else {
                $errorText = [string]$responseBody
            }
            $response.Dispose()
        } else {
            $errorText = "request aborted by harness after $stopReason"
        }
    } catch {
        $errorText = $_.Exception.Message
    }
    $requestStopwatch.Stop()
    $requestOk = ($httpStatus -eq 200 -and $completionTokens -gt 0)
    if (-not $requestOk) { $requestFailures++ }

    $requestLog = [ordered]@{
        timestamp_utc    = (Get-Date).ToUniversalTime().ToString("o")
        elapsed_seconds  = [math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
        request_index    = $requestCount
        prompt_id        = $prompt.id
        max_tokens       = 32
        temperature      = $temperature
        http_status      = $httpStatus
        ok               = $requestOk
        latency_ms       = [math]::Round($requestStopwatch.Elapsed.TotalMilliseconds, 1)
        prompt_tokens    = $promptTokens
        completion_tokens = $completionTokens
        finish_reason    = $finishReason
        error            = $errorText
    }
    $requestLog | ConvertTo-Json -Compress | Add-Content -Path $requestsJsonl -Encoding UTF8
    $requestCount++
    if ($stopReason -ne "duration") { break }
}
$httpClient.Dispose()

# Final sample at the end of the measured window.
try {
    $lastSample = Get-ZoeSample -BaseUrl $ApiBaseUrl `
        -ExpectedPid $initialPid `
        -ExpectedInstance $initialInstance `
        -ElapsedSeconds $stopwatch.Elapsed.TotalSeconds
    Write-SampleRow $lastSample
    $sampleCount++
} catch {
    $monitoringGap = $true
    $stopReason = "sample_failure"
}

$stopwatch.Stop()
$elapsedSeconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
$endMetrics = $null
try { $endMetrics = Invoke-RestMethod -Uri "$ApiBaseUrl/metrics" -TimeoutSec 30 } catch {}
$inferenceErrorsAtEnd = if ($endMetrics) { [int64]$endMetrics.metrics.inference_errors_total } else { $inferenceErrorsAtStart }
$inferenceErrorDelta = $inferenceErrorsAtEnd - $inferenceErrorsAtStart
$requestDelta = if ($endMetrics) { [int64]$endMetrics.metrics.inference_requests_total - $requestsAtStart } else { 0 }

$minimumSamples = [math]::Floor($DurationSeconds / $SampleIntervalSec) - 5
$verdict = "PASS"
if ($SelfTest) {
    $verdict = if ($requestFailures -eq 0 -and -not $monitoringGap -and $sampleCount -ge 5) {
        "HARNESS_SELFTEST_PASS"
    } else {
        "HARNESS_SELFTEST_FAIL"
    }
} else {
    if ($stopReason -ne "duration") {
        $verdict = "INTERRUPTED"
    } elseif ($elapsedSeconds -lt $DurationSeconds -or $monitoringGap -or $sampleCount -lt $minimumSamples) {
        $verdict = "INTERRUPTED"
    } elseif ($requestFailures -gt 0 -or $inferenceErrorDelta -ne 0) {
        $verdict = "FAIL"
    }
}

$meta.verdict = $verdict
$meta.ended_utc = (Get-Date).ToUniversalTime().ToString("o")
$meta.elapsed_seconds = $elapsedSeconds
$meta.samples = $sampleCount
$meta.requests = $requestCount
$meta.request_failures = $requestFailures
$meta.inference_errors_at_start = $inferenceErrorsAtStart
$meta.inference_errors_at_end = $inferenceErrorsAtEnd
$meta.inference_error_delta = $inferenceErrorDelta
$meta.inference_requests_at_start = $requestsAtStart
$meta.inference_requests_at_end = if ($endMetrics) { [int64]$endMetrics.metrics.inference_requests_total } else { $requestsAtStart }
$meta.inference_requests_delta = $requestDelta
$meta.monitoring_gap = $monitoringGap
$meta.stop_reason = $stopReason
$meta.final_backend_status = if ($lastSample) { $lastSample.backend_status } else { "Unknown" }
$meta.final_model_loaded = if ($lastSample) { $lastSample.model_loaded } else { $false }
$meta | ConvertTo-Json | Set-Content -Path $metaPath -Encoding UTF8
$meta | ConvertTo-Json | Set-Content -Path $summaryPath -Encoding UTF8

Write-Host "Run $RunId finished: $verdict"
Write-Host "  elapsed=${elapsedSeconds}s samples=$sampleCount requests=$requestCount failures=$requestFailures"
Write-Host "  inference_errors_delta=$inferenceErrorDelta monitoring_gap=$monitoringGap stop_reason=$stopReason"
Write-Host "  output: $runDir"

if ($serverProcess) {
    try {
        Invoke-RestMethod -Method Post `
            -Uri "$ApiBaseUrl/api/runtime/shutdown" `
            -ContentType "application/json" `
            -Body "{}" `
            -TimeoutSec 10 | Out-Null
    } catch {
        Write-Warning "Shutdown request failed: $($_.Exception.Message)"
    }
    if (-not $serverProcess.WaitForExit(30000)) {
        Write-Warning "Server did not exit within 30 seconds; killing PID $($serverProcess.Id)."
        $serverProcess.Kill()
    }
}

if ($verdict -eq "PASS" -or $verdict -eq "HARNESS_SELFTEST_PASS") { exit 0 }
exit 1
