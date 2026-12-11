param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$RuntimeDir = Join-Path $Root "runtime"
$PyExe = Join-Path $RuntimeDir "python.exe"

if ((Test-Path $PyExe) -and -not $Force) {
    Write-Host "[Wooper] Private embedded runtime already present at $RuntimeDir"
    exit 0
}

Write-Host "=== Building Self-Contained Private Python 3.12 Runtime (Zero System Python Required) ==="
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

# 1. Download official Windows Embeddable Python 3.12.10 (~10 MB, 100% portable!)
$EmbedZip = Join-Path $env:TEMP "python-3.12.10-embed-amd64.zip"
if (-not (Test-Path $EmbedZip)) {
    Write-Host "Downloading portable Python 3.12.10 embeddable runtime..."
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" -OutFile $EmbedZip
}
Expand-Archive -Path $EmbedZip -DestinationPath $RuntimeDir -Force

# 2. Enable site-packages & Wooper root inside python312._pth
$PthFile = Join-Path $RuntimeDir "python312._pth"
if (Test-Path $PthFile) {
    $lines = @(
        "python312.zip",
        ".",
        "..",
        "Lib\site-packages",
        "import site"
    )
    Set-Content -Path $PthFile -Value $lines -Encoding ASCII
}

# 3. Bootstrap pip inside the private runtime
$GetPip = Join-Path $env:TEMP "get-pip.py"
if (-not (Test-Path $GetPip)) {
    Write-Host "Downloading pip bootstrap..."
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip
}
& $PyExe $GetPip --no-warn-script-location --quiet

# 4. Auto-detect GPU & install all dependencies strictly inside Wooper/runtime/
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasNvidia) {
    Write-Host "NVIDIA GPU detected — installing CUDA PyTorch + ONNX Runtime into private runtime..."
    & $PyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --no-warn-script-location
    & $PyExe -m pip install onnxruntime-gpu --no-warn-script-location --quiet
} else {
    Write-Host "Installing CPU PyTorch + ONNX Runtime into private runtime..."
    & $PyExe -m pip install torch torchvision onnxruntime --no-warn-script-location
}

Write-Host "Installing Wooper dependencies into private runtime..."
& $PyExe -m pip install -e $Root --no-build-isolation --no-warn-script-location

Write-Host "=== Self-contained runtime ready at $RuntimeDir ==="
