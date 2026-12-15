# Solar Diffusion 训练启动脚本
# ==============================
# 根据 GPU 类型自动选择配置

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Solar Diffusion — 三阶段训练启动" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 检测 GPU
$gpuName = (python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')") 2>$null
$gpuMem = (python -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / 1024**3) if torch.cuda.is_available() else 0)") 2>$null

Write-Host "GPU: $gpuName ($gpuMem GB)" -ForegroundColor Green

# 选择配置
if ($gpuName -match "5090") {
    $ConfigFile = "$ScriptDir\config_a100.json"
    Write-Host "检测到 RTX 5090，使用 5090/大显存配置" -ForegroundColor Yellow
} elseif ($gpuMem -ge 40) {
    $ConfigFile = "$ScriptDir\config_a100.json"
    Write-Host "使用大显存配置 (A100-80GB 等)" -ForegroundColor Yellow
} elseif ($gpuMem -ge 16) {
    $ConfigFile = "$ScriptDir\config_default.json"
    Write-Host "使用默认配置 (batch_size=4)" -ForegroundColor Yellow
} else {
    $ConfigFile = "$ScriptDir\config_small_gpu.json"
    Write-Host "使用小显存配置 (batch_size=1, grad_accum=4)" -ForegroundColor Yellow
}

# 检查数据
$dataRoot = "f:\project_2026\solar_lightcurve_dataset_2"
if (-not (Test-Path "$dataRoot\06_dataset_index\dataset_index.jsonl")) {
    Write-Host "错误: 数据集索引文件不存在: $dataRoot\06_dataset_index\dataset_index.jsonl" -ForegroundColor Red
    Write-Host "请先运行步骤 6 构建数据集索引" -ForegroundColor Red
    exit 1
}

# 启动训练（从 project_2026 根目录运行）
Write-Host ""
Write-Host "启动训练..." -ForegroundColor Cyan
Push-Location "$ScriptDir\.."
python "training\train.py" --config "$ConfigFile" --dataset_root "$dataRoot"
Pop-Location

Write-Host "训练完成!" -ForegroundColor Green
