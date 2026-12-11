param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$RuntimeDir = Join-Path $Root "runtime"
$PyExe = Join-Path $RuntimeDir "python.exe"

# 0. Ensure Microsoft Visual C++ Redistributable (msvcp140.dll / vcomp140.dll) is present!
# Required by PyTorch (c10.dll) and native OpenMP DLLs on fresh Windows / Sandbox machines.
$sysMsvcp = Join-Path $env:WINDIR "System32\msvcp140.dll"
$rtMsvcp  = Join-Path $RuntimeDir "msvcp140.dll"
if (-not (Test-Path $sysMsvcp) -and -not (Test-Path $rtMsvcp)) {
    Write-Host "[Wooper] Installing Microsoft Visual C++ Redistributable (required for PyTorch/CUDA DLLs)..."
    $vcExe = Join-Path $env:TEMP "vc_redist.x64.exe"
    try {
        Invoke-WebRequest -Uri "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile $vcExe -UseBasicParsing
        $p = Start-Process -FilePath $vcExe -ArgumentList "/install","/quiet","/norestart" -Wait -PassThru
        Remove-Item $vcExe -Force -ErrorAction SilentlyContinue
        if ($p.ExitCode -eq 0 -or $p.ExitCode -eq 3010 -or $p.ExitCode -eq 1638) {
            Write-Host "[Wooper] Visual C++ Redistributable installed successfully."
        } else {
            Write-Host "[Wooper] Warning: vc_redist installer exited with code $($p.ExitCode). If DLL loading fails, run vc_redist.x64.exe as Administrator."
        }
    } catch {
        Write-Host "[Wooper] Warning: Could not auto-install VC++ Redistributable: $_"
    }
}

# Register Wooper root on User PATH so `wooper` works globally from any terminal!
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$normRoot = $Root.TrimEnd('\')
$entries = @()
if ($userPath) {
    $entries = $userPath -split ';' | ForEach-Object { $_.Trim().TrimEnd('\') } | Where-Object { $_ }
}
if ($entries -notcontains $normRoot) {
    $newUserPath = if ($userPath) { "$normRoot;$userPath" } else { "$normRoot" }
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    $env:Path = "$normRoot;$env:Path"
    Write-Host "[Wooper] Registered global 'wooper' command on User PATH ($normRoot)."
}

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
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" -OutFile $EmbedZip -UseBasicParsing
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
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip -UseBasicParsing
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

Write-Host "=== Self-contained runtime ready! You can now run 'wooper doctor' or 'wooper serve' from any terminal ==="
