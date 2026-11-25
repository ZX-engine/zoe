param(
    [string]$Exe = "target\release\zoe.exe",
    [string]$ApiBaseUrl = "http://127.0.0.1:8080",
    [string]$OutputDir = "target\logs\p306-ui",
    [int]$LoadTimeoutSeconds = 240
)

# P3-06 desktop UI verification.
#
# Launches the real Slint desktop application, verifies the window renders,
# clicks the actual "Model Management" tab and "Load Model"/"Unload Model"
# buttons with the Win32 mouse, cross-checks every state transition against the
# live API, and saves screenshots as evidence. It does not use the API to
# perform the load/unload actions; the clicks drive the UI callbacks.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
$exePath = (Resolve-Path $Exe).Path
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$OutputDir = (Resolve-Path $OutputDir).Path
$startedUtc = (Get-Date).ToUniversalTime()

Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class ZoeUiWin32 {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint flags, uint dx, uint dy, uint data, UIntPtr extra);
}
"@

function Save-WindowScreenshot {
    param([IntPtr]$Handle, [string]$Path)
    $rect = New-Object ZoeUiWin32+RECT
    if (-not [ZoeUiWin32]::GetWindowRect($Handle, [ref]$rect)) {
        throw "GetWindowRect failed"
    }
    $width = $rect.Right - $rect.Left
    $height = $rect.Bottom - $rect.Top
    if ($width -le 0 -or $height -le 0) { throw "invalid window size ${width}x${height}" }
    $bitmap = New-Object System.Drawing.Bitmap $width, $height
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    try {
        $graphics.CopyFromScreen($rect.Left, $rect.Top, 0, 0, $bitmap.Size)
        $bitmap.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $graphics.Dispose()
        $bitmap.Dispose()
    }
    return [pscustomobject]@{ path = $Path; width = $width; height = $height }
}

function Invoke-WindowClick {
    param([IntPtr]$Handle, [int]$RelativeX, [int]$RelativeY)
    [ZoeUiWin32]::SetForegroundWindow($Handle) | Out-Null
    Start-Sleep -Milliseconds 300
    $rect = New-Object ZoeUiWin32+RECT
    if (-not [ZoeUiWin32]::GetWindowRect($Handle, [ref]$rect)) {
        throw "GetWindowRect failed"
    }
    $x = $rect.Left + $RelativeX
    $y = $rect.Top + $RelativeY
    [ZoeUiWin32]::SetCursorPos($x, $y) | Out-Null
    Start-Sleep -Milliseconds 150
    [ZoeUiWin32]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero)
    [ZoeUiWin32]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 250
}

function Get-ZoeStatus {
    return Invoke-RestMethod -Uri "$ApiBaseUrl/api/status" -TimeoutSec 10
}

function Wait-UiState {
    param(
        [scriptblock]$Condition,
        [string]$Description,
        [int]$TimeoutSeconds = 60
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $last = $null
    while ((Get-Date) -lt $deadline) {
        try {
            $last = Get-ZoeStatus
            if (& $Condition $last) { return $last }
        } catch {
            # The API may still be starting.
        }
        Start-Sleep -Seconds 1
    }
    $detail = if ($last) { $last | ConvertTo-Json -Depth 5 -Compress } else { "no status" }
    throw "timed out waiting for $Description; last status: $detail"
}

$process = $null
$summary = [ordered]@{
    started_utc = $startedUtc.ToString("o")
    exe = $exePath
    api_base_url = $ApiBaseUrl
    pid = $null
    window_title = $null
    window_size = $null
    screenshots = @()
    load_started_utc = $null
    load_ready_utc = $null
    load_seconds = $null
    unload_started_utc = $null
    unload_ready_utc = $null
    unload_seconds = $null
    final_backend_status = $null
    final_model_loaded = $null
    exit_code = $null
    verdict = "FAIL"
}

try {
    Write-Host "Launching $exePath"
    $process = Start-Process -FilePath $exePath -WorkingDirectory $repoRoot -PassThru
    $summary.pid = $process.Id

    $windowDeadline = (Get-Date).AddSeconds(30)
    do {
        Start-Sleep -Milliseconds 250
        $process.Refresh()
        if ($process.HasExited) { throw "UI process exited during startup with code $($process.ExitCode)" }
    } while ($process.MainWindowHandle -eq 0 -and (Get-Date) -lt $windowDeadline)

    if ($process.MainWindowHandle -eq 0) { throw "UI window did not appear within 30 s" }
    Write-Host "Window handle $($process.MainWindowHandle)"
    [ZoeUiWin32]::SetForegroundWindow($process.MainWindowHandle) | Out-Null
    Start-Sleep -Seconds 2

    # Health/status must be live before interacting with the UI.
    $status = Wait-UiState -Condition { param($s) $s.backend_status -eq "Unloaded" } `
        -Description "unloaded backend at startup" -TimeoutSeconds 60
    $summary.window_title = (Get-Process -Id $process.Id).MainWindowTitle
    $shot = Save-WindowScreenshot -Handle $process.MainWindowHandle `
        -Path (Join-Path $OutputDir "01-live-telemetry.png")
    $summary.window_size = "$($shot.width)x$($shot.height)"
    $summary.screenshots += $shot.path

    # Model Management tab: center of the tab at window-relative (320, 140).
    Invoke-WindowClick -Handle $process.MainWindowHandle -RelativeX 320 -RelativeY 140
    Start-Sleep -Seconds 1
    $shot = Save-WindowScreenshot -Handle $process.MainWindowHandle `
        -Path (Join-Path $OutputDir "02-model-management-unloaded.png")
    $summary.screenshots += $shot.path

    # "Load Model" button: window-relative (252, 389).
    $summary.load_started_utc = (Get-Date).ToUniversalTime().ToString("o")
    Invoke-WindowClick -Handle $process.MainWindowHandle -RelativeX 252 -RelativeY 389
    $loadStart = Get-Date
    $status = Wait-UiState -Condition {
        param($s) $s.model_loaded -and $s.backend_status -eq "Ready"
    } -Description "UI-triggered model load" -TimeoutSeconds $LoadTimeoutSeconds
    $summary.load_ready_utc = (Get-Date).ToUniversalTime().ToString("o")
    $summary.load_seconds = [math]::Round(((Get-Date) - $loadStart).TotalSeconds, 2)
    Write-Host "UI load completed in $($summary.load_seconds) s"
    Start-Sleep -Seconds 1
    $shot = Save-WindowScreenshot -Handle $process.MainWindowHandle `
        -Path (Join-Path $OutputDir "03-model-loaded.png")
    $summary.screenshots += $shot.path
    $summary.loaded_metrics = $status.model_runtime

    # "Unload Model" button: window-relative (668, 389).
    $summary.unload_started_utc = (Get-Date).ToUniversalTime().ToString("o")
    Invoke-WindowClick -Handle $process.MainWindowHandle -RelativeX 668 -RelativeY 389
    $unloadStart = Get-Date
    $status = Wait-UiState -Condition {
        param($s) (-not $s.model_loaded) -and $s.backend_status -eq "Unloaded"
    } -Description "UI-triggered unload" -TimeoutSeconds 60
    $summary.unload_ready_utc = (Get-Date).ToUniversalTime().ToString("o")
    $summary.unload_seconds = [math]::Round(((Get-Date) - $unloadStart).TotalSeconds, 2)
    Write-Host "UI unload completed in $($summary.unload_seconds) s"
    Start-Sleep -Seconds 1
    $shot = Save-WindowScreenshot -Handle $process.MainWindowHandle `
        -Path (Join-Path $OutputDir "04-model-unloaded.png")
    $summary.screenshots += $shot.path

    $summary.final_backend_status = [string]$status.backend_status
    $summary.final_model_loaded = [bool]$status.model_loaded

    # Close the window and require a clean process exit.
    $process.CloseMainWindow() | Out-Null
    if (-not $process.WaitForExit(30000)) {
        throw "UI process did not exit within 30 s of closing the window"
    }
    $summary.exit_code = $process.ExitCode
    if ($process.ExitCode -ne 0) { throw "UI process exited with code $($process.ExitCode)" }

    $summary.verdict = "PASS"
    Write-Host "P3-06 UI verification PASSED"
} catch {
    $summary.failure = $_.Exception.Message
    Write-Host "P3-06 UI verification FAILED: $($summary.failure)" -ForegroundColor Red
    if ($process -and -not $process.HasExited) {
        $process.Kill()
        $process.WaitForExit(10000) | Out-Null
    }
    throw
} finally {
    $summary.ended_utc = (Get-Date).ToUniversalTime().ToString("o")
    $summary | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $OutputDir "summary.json") -Encoding UTF8
}
