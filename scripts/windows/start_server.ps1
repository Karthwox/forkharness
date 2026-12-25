# Start llama-server for the fork harness (Windows, PowerShell).
#   .\scripts\windows\start_server.ps1 -LlamaDir C:\llama -Model models\qwen2.5-coder-3b-instruct-q8_0.gguf
# Leave this window open while the harness runs.
param(
    [Parameter(Mandatory = $true)][string]$LlamaDir,
    [Parameter(Mandatory = $true)][string]$Model,
    [int]$Port = 8080,
    [int]$Ctx = 16384,        # per slot: prompt + all turns of one run must fit
    [int]$Parallel = 1,       # must equal [run] concurrency in the config
    [int]$GpuLayers = 99,     # 99 = put every layer on the GPU; 0 = CPU only
    [string]$SlotDir = "slots"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $SlotDir | Out-Null
$slotPath = (Resolve-Path $SlotDir).Path
$exe = Join-Path $LlamaDir "llama-server.exe"
if (-not (Test-Path $exe)) { throw "llama-server.exe not found in $LlamaDir" }
Write-Host "Devices llama.cpp can see:"
& $exe --list-devices
$totalCtx = $Ctx * $Parallel
& $exe -m $Model --host 127.0.0.1 --port $Port -c $totalCtx -np $Parallel `
    -ngl $GpuLayers --slot-save-path $slotPath --no-webui
