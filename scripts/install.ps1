param(
    [switch]$SystemPython,
    [switch]$RebuildNative
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "=== Wooper All-Inclusive Automated Installer (Windows) ==="

function Resolve-Python310Plus {
    foreach ($cmd in @("python", "py -3")) {
        try {
            $exe = ($cmd -split " ")[0]
            if (Get-Command $exe -ErrorAction SilentlyContinue) {
                $ver = & $exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($ver -and ([version]$ver -ge [version]"3.10")) {
                    return $exe
                }
            }
        } catch {}
    }
    $std = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (Test-Path $std) { return $std }
    return $null
}

# 1. Zero-Prerequisite Python Bootstrap (auto-installs Python 3.12 if missing!)
$SysPy = Resolve-Python310Plus
if (-not $SysPy) {
    Write-Host "Python 3.10+ not found — installing Python 3.12 automatically..."
    $installed = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        try {
            winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements | Out-Null
            $SysPy = Resolve-Python310Plus
            if ($SysPy) { $installed = $true }
        } catch {}
    }
    if (-not $installed) {
        $tmpExe = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
        Write-Host "Downloading official Python 3.12.10 installer..."
        Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -OutFile $tmpExe
        Start-Process -FilePath $tmpExe -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_test=0" -Wait
        Remove-Item $tmpExe -Force -ErrorAction SilentlyContinue
        $SysPy = Resolve-Python310Plus
    }
    if (-not $SysPy) {
        throw "Failed to install Python 3.12 automatically. Please install Python 3.10+ and re-run."
    }
}
Write-Host "Using Python: $SysPy"

# 2. Isolated Self-Contained Virtual Environment (default: %USERPROFILE%\.wooper\venv)
$PyExe = $SysPy
$BinDir = $null
if (-not $SystemPython) {
    $VenvDir = Join-Path $env:USERPROFILE ".wooper\venv"
    if (-not (Test-Path $VenvDir)) {
        Write-Host "Creating isolated Wooper environment at $VenvDir..."
        & $SysPy -m venv $VenvDir
    }
    $PyExe = Join-Path $VenvDir "Scripts\python.exe"
    $BinDir = Join-Path $VenvDir "Scripts"
}

& $PyExe -m pip install --upgrade pip --quiet

# 3. Auto-detect GPU vendor and install hardware-matched PyTorch + ONNX Runtime
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$torchCheck = & $PyExe -c "import torch; print(torch.cuda.is_available())" 2>$null
if (-not $torchCheck) {
    if ($hasNvidia) {
        Write-Host "NVIDIA GPU detected — installing CUDA-accelerated PyTorch..."
        & $PyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        & $PyExe -m pip install onnxruntime-gpu --quiet
    } else {
        Write-Host "No NVIDIA GPU detected — installing CPU PyTorch & ONNX Runtime..."
        & $PyExe -m pip install torch torchvision onnxruntime
    }
}

# 4. Install Wooper & all runtime dependencies
Write-Host "Installing Wooper engine and CLI..."
& $PyExe -m pip install -e $Root --no-build-isolation

# 5. Native C++/CUDA acceleration (prebuilt multi-arch DLLs are bundled; no C++ compiler needed!)
$hasNvcc = [bool](Get-Command nvcc -ErrorAction SilentlyContinue)
$dll1 = Join-Path $Root "wooper\native\wooper_obt.dll"
$dll2 = Join-Path $Root "wooper\native\wooper_llm_core.dll"
$dll3 = Join-Path $Root "wooper\native\wooper_cpu_core.dll"
if ($RebuildNative -and $hasNvcc) {
    & (Join-Path $PSScriptRoot "build_native.ps1")
} elseif ((Test-Path $dll1) -and (Test-Path $dll2) -and (Test-Path $dll3)) {
    Write-Host "Using bundled prebuilt multi-architecture C++/CUDA & AVX2 CPU engines."
} elseif ($hasNvcc) {
    & (Join-Path $PSScriptRoot "build_native.ps1")
}

# 6. Register Wooper CLI globally on User PATH so `wooper` works from any new terminal
if ($BinDir -and (Test-Path $BinDir)) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($userPath -notlike "*$BinDir*") {
        [Environment]::SetEnvironmentVariable("Path", "$BinDir;$userPath", "User")
        $env:Path = "$BinDir;$env:Path"
        Write-Host "Added $BinDir to User PATH."
    }
}

& $PyExe -m wooper doctor
Write-Host "=== Wooper installed and ready! Run 'wooper serve' or 'wooper --help' ==="
