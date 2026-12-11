# 启动酒店评论情感判断的可视化工作台（PowerShell 7）。
# 用法：pwsh -NoProfile -File code/scripts/start_visualization.ps1
# 两个服务分别在新窗口运行；关闭对应窗口即可停止。

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$code = Join-Path $repo 'code'

function Test-InferenceReady {
  try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8766/health' -TimeoutSec 3
    return [bool]$health.ready
  } catch {
    return $false
  }
}

Write-Host "仓库目录: $repo"

if (-not (Test-InferenceReady)) {
  Write-Host '启动常驻推理服务（8766，CUDA Graph）...'
  Start-Process pwsh -ArgumentList @(
    '-NoProfile',
    '-Command',
    "Set-Location '$code'; uv run python src/inference_service.py --device cuda --cuda-graph"
  ) -WorkingDirectory $code
} else {
  Write-Host '推理服务已在运行，跳过启动。'
}

$deadline = (Get-Date).AddSeconds(120)
$ready = $false
while ((Get-Date) -lt $deadline) {
  if (Test-InferenceReady) {
    $ready = $true
    break
  }
  Start-Sleep -Seconds 2
}
if (-not $ready) {
  throw '推理服务在 120 秒内未就绪，请查看新窗口中的错误日志。'
}

Write-Host '推理服务已就绪，启动界面服务（8765）...'
Start-Process pwsh -ArgumentList @(
  '-NoProfile',
  '-Command',
  "Set-Location '$code'; uv run python ../visualization/server.py"
) -WorkingDirectory $code

Write-Host ''
Write-Host '工作台地址: http://127.0.0.1:8765'
Write-Host 'CLI 验证: cd code; uv run python scripts/predict_remote.py --input ../data/sample_input.csv --mode sample'
Start-Process 'http://127.0.0.1:8765'
