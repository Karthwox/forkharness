# Unattended two-stage task screen (Qwen3-30B-A3B, thinking off). Resumable: run it again
# after a restart and it carries on. Restarts llama-server and Docker if a pass fails.
#   powershell -ExecutionPolicy Bypass -File scripts\windows\task_screen.ps1
param([string]$Config = "configs/task_screen_q3_30b.toml", [string]$Run = "task_screen_q3_30b",
      [string]$Model = "models\Qwen3-30B-A3B-Q3_K_M.gguf", [int]$MaxPasses = 40)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$logs = "runs\screen_logs"; New-Item -ItemType Directory -Force $logs | Out-Null
function Write-Step($m) { "$(Get-Date -Format s) $m" | Add-Content "$logs\ts_steps.log" }
function Test-Health { try { return (Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).status -eq "ok" } catch { return $false } }
function Start-Llama {
    Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object CommandLine -match ([regex]::Escape((Split-Path $Model -Leaf))) | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
    Start-Sleep 5
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File scripts\windows\start_server.ps1 -LlamaDir C:\llama -Ctx 28672 -Model $Model" -RedirectStandardOutput "$logs\server_ts.out.log" -RedirectStandardError "$logs\server_ts.err.log"
    foreach ($i in 1..180) { if (Test-Health) { return $true }; Start-Sleep 2 }
    return $false
}
function Test-Docker {
    docker info --format '{{.ServerVersion}}' *> $null
    if ($LASTEXITCODE -eq 0) { return $true }
    Write-Step "docker not answering; starting Docker Desktop"
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe" -ErrorAction SilentlyContinue
    foreach ($i in 1..60) { Start-Sleep 5; docker info --format '{{.ServerVersion}}' *> $null; if ($LASTEXITCODE -eq 0) { return $true } }
    return $false
}
Write-Step "RUNNER START pid $PID"
for ($pass = 1; $pass -le $MaxPasses; $pass++) {
    if (Test-Path "runs\$Run\DONE") { break }
    if (-not (Test-Docker)) { Write-Step "docker unavailable; waiting 5 min"; Start-Sleep 300; continue }
    if (-not (Test-Health)) { if (-not (Start-Llama)) { Write-Step "llama-server did not start; waiting 2 min"; Start-Sleep 120; continue } }
    Write-Step "PASS $pass START"
    $p = Start-Process .venv\Scripts\python.exe -ArgumentList "scripts/task_screen.py --config $Config" -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$logs\ts_pass$pass.out.log" -RedirectStandardError "$logs\ts_pass$pass.err.log"
    Write-Step "PASS $pass END exit $($p.ExitCode)"
    if ($p.ExitCode -eq 0) { break }
    Start-Llama | Out-Null
}
.venv\Scripts\python.exe scripts/task_screen.py --config $Config report
Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object CommandLine -match ([regex]::Escape((Split-Path $Model -Leaf))) | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
Write-Step "RUNNER END"
