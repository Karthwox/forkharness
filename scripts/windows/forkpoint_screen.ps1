# Overnight fork-point screen on the laptop. Starts llama-server (28672 tokens per slot:
# longest point 9989 + 4 answers x 3072 + 4 feedback turns of up to ~1300), prefills each fork point's KV cache
# from its saved tokens, then runs branches, checks and the report. Logs: runs\screen_logs.
#   powershell -ExecutionPolicy Bypass -File scripts\windows\forkpoint_screen.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$cfg = "configs/forkpoint_screen_v1.toml"; $run = "forkpoint_screen_v1"; $logs = "runs\screen_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File scripts\windows\start_server.ps1 -LlamaDir C:\llama -Ctx 28672 -Model models\Qwen3-Coder-30B-A3B-Instruct-Q3_K_M.gguf" -RedirectStandardOutput "$logs\server_fp.out.log" -RedirectStandardError "$logs\server_fp.err.log"
$ok = $false
foreach ($i in 1..120) { try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).status -eq "ok") { $ok = $true; break } } catch {}; Start-Sleep 2 }
if (-not $ok) { throw "llama-server did not start" }
foreach ($step in @("scripts/fork_candidates.py kv --run $run", "-m forkharness.v1 branches --config $cfg", "-m forkharness.v1 checks --config $cfg", "-m forkharness.v1 report --config $cfg")) {
    "$(Get-Date -Format s) START $step" | Add-Content "$logs\fp_steps.log"
    $p = Start-Process .venv\Scripts\python.exe -ArgumentList $step -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$logs\fp_$($step.Split(' ')[1]).out.log" -RedirectStandardError "$logs\fp_$($step.Split(' ')[1]).err.log"
    "$(Get-Date -Format s) END $step exit $($p.ExitCode)" | Add-Content "$logs\fp_steps.log"
    if ($p.ExitCode -ne 0) { throw "step failed: $step" }
}
