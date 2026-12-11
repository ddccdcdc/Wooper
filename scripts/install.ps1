param(
    [switch]$UseVenv,
    [switch]$RebuildNative
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "=== Wooper Universal Automated Installer (Windows) ==="

$PyExe = "python"
if ($UseVenv) {
    $VenvDir = Join-Path $Root ".venv"
    if (-not (Test-Path $VenvDir)) {
        Write-Host "Creating isolated Python virtual environment at $VenvDir..."
        python -m venv $VenvDir
    }
    $PyExe = Join-Path $VenvDir "Scripts\python.exe"
}

# 1. Auto-detect GPU vendor and install hardware-matched PyTorch if missing
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$torchCheck = & $PyExe -c "import torch; print(torch.cuda.is_available())" 2>$null
if (-not $torchCheck) {
    if ($hasNvidia) {
        Write-Host "NVIDIA GPU detected — installing CUDA-accelerated PyTorch..."
        & $PyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    } else {
        Write-Host "No NVIDIA GPU detected — installing CPU PyTorch..."
        & $PyExe -m pip install torch torchvision
    }
}

# 2. Install Wooper package & CLI
& $PyExe -m pip install -e $Root --no-build-isolation --no-deps

# 3. Compile multi-architecture CUDA engines if nvcc is available
$hasNvcc = [bool](Get-Command nvcc -ErrorAction SilentlyContinue)
$dll1 = Join-Path $Root "wooper\native\wooper_obt.dll"
$dll2 = Join-Path $Root "wooper\native\wooper_llm_core.dll"
if ($hasNvcc -and ($RebuildNative -or -not (Test-Path $dll1) -or -not (Test-Path $dll2))) {
    & (Join-Path $PSScriptRoot "build_native.ps1")
} elseif (-not $hasNvcc) {
    Write-Host "Note: nvcc not found; Wooper will use prebuilt binaries or PyTorch/ONNX/llama.cpp fallback."
}

& $PyExe -m wooper doctor
Write-Host "=== Wooper installed and ready! Run 'wooper serve' or 'wooper --help' ==="
