param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$RuntimeDir = Join-Path $Root "runtime"
$PyExe = Join-Path $RuntimeDir "python.exe"
$UvExe = Join-Path $RuntimeDir "uv.exe"
$Sw = [System.Diagnostics.Stopwatch]::StartNew()

Add-Type -AssemblyName System.IO.Compression.FileSystem
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Show-Step {
    param([int]$Step, [int]$Total, [string]$Message)
    $pct = [int](($Step - 1) * 100 / $Total)
    $filled = [int]([math]::Round($pct / 5))
    $bar = ("#" * $filled) + ("-" * (20 - $filled))
    $elapsed = [int]$Sw.Elapsed.TotalSeconds
    Write-Host ""
    Write-Host ("[{0}] {1,3}% | Step {2}/{3}: {4} ({5}s)" -f $bar, $pct, $Step, $Total, $Message, $elapsed) -ForegroundColor Cyan
}

function Download-WithProgress {
    param([string]$Url, [string]$OutFile, [string]$Label)
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.UserAgent = "Wooper-Installer/0.3.3"
    $req.AllowAutoRedirect = $true
    $req.Timeout = 30000
    $resp = $req.GetResponse()
    $totalBytes = $resp.ContentLength
    $inStream = $resp.GetResponseStream()
    $outStream = [System.IO.File]::Create($OutFile)
    try {
        $buffer = New-Object byte[] 65536
        $downloaded = 0L
        $lastUpdate = [Environment]::TickCount
        while (($read = $inStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $outStream.Write($buffer, 0, $read)
            $downloaded += $read
            $now = [Environment]::TickCount
            if (($now - $lastUpdate) -ge 150) {
                $lastUpdate = $now
                $mbDone = $downloaded / 1MB
                if ($totalBytes -gt 0) {
                    $mbTot = $totalBytes / 1MB
                    $p = [int]([math]::Min(100, ($downloaded * 100) / $totalBytes))
                    $f = [int]([math]::Round($p / 5))
                    $b = ("#" * $f) + ("-" * (20 - $f))
                    Write-Host -NoNewline ("`r  {0}: [{1}] {2,3}% ({3:N1} / {4:N1} MB)   " -f $Label, $b, $p, $mbDone, $mbTot)
                } else {
                    Write-Host -NoNewline ("`r  {0}: {1:N1} MB downloaded...   " -f $Label, $mbDone)
                }
            }
        }
        $mbDone = $downloaded / 1MB
        Write-Host ("`r  {0}: [####################] 100% ({1:N1} MB)   " -f $Label, $mbDone) -ForegroundColor Green
    } finally {
        $outStream.Close()
        $inStream.Close()
        $resp.Close()
    }
}

function Extract-ZipFast {
    param([string]$ZipPath, [string]$DestDir)
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $targetPath = Join-Path $DestDir $entry.FullName
            if ($entry.FullName.EndsWith("/") -or $entry.FullName.EndsWith("\")) {
                New-Item -ItemType Directory -Force -Path $targetPath | Out-Null
            } else {
                $parent = Split-Path -Parent $targetPath
                if ($parent -and -not (Test-Path $parent)) {
                    New-Item -ItemType Directory -Force -Path $parent | Out-Null
                }
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $targetPath, $true)
            }
        }
    } finally {
        $zip.Dispose()
    }
}

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  Wooper Self-Contained Runtime Setup (Zero Prerequisites)" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

# Step 1/6: VC++ Redistributable + Global PATH
Show-Step 1 6 "Checking System Runtime (VC++ Redistributable) & Global PATH"
$sysMsvcp = Join-Path $env:WINDIR "System32\msvcp140.dll"
$rtMsvcp  = Join-Path $RuntimeDir "msvcp140.dll"
if (-not (Test-Path $sysMsvcp) -and -not (Test-Path $rtMsvcp)) {
    $vcExe = Join-Path $env:TEMP "vc_redist.x64.exe"
    try {
        Download-WithProgress -Url "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile $vcExe -Label "VC++ Redistributable"
        Write-Host "  Installing Microsoft Visual C++ Redistributable..."
        $p = Start-Process -FilePath $vcExe -ArgumentList "/install","/quiet","/norestart" -Wait -PassThru
        Remove-Item $vcExe -Force -ErrorAction SilentlyContinue
        if ($p.ExitCode -eq 0 -or $p.ExitCode -eq 3010 -or $p.ExitCode -eq 1638) {
            Write-Host "  Visual C++ Redistributable installed successfully." -ForegroundColor Green
        } else {
            Write-Host "  Warning: vc_redist installer exited with code $($p.ExitCode)." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "  Warning: Could not auto-install VC++ Redistributable: $_" -ForegroundColor Yellow
    }
} else {
    Write-Host "  Microsoft Visual C++ Redistributable already present." -ForegroundColor Green
}

# Register Wooper root on User PATH so `wooper` works globally from any terminal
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
    Write-Host "  Registered global 'wooper' command on User PATH ($normRoot)." -ForegroundColor Green
}

if ((Test-Path $PyExe) -and -not $Force) {
    Write-Host "[Wooper] Private embedded runtime already present at $RuntimeDir" -ForegroundColor Green
    exit 0
}

# Step 2/6: Detect GPU Hardware
Show-Step 2 6 "Detecting GPU Hardware & Acceleration Backend"
$nvidiaSmi = $null
$smiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smiCmd) { $nvidiaSmi = $smiCmd.Source }
elseif (Test-Path "$env:WINDIR\System32\nvidia-smi.exe") { $nvidiaSmi = "$env:WINDIR\System32\nvidia-smi.exe" }
elseif (Test-Path "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe") { $nvidiaSmi = "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe" }

$hasNvidia = $false
if ($nvidiaSmi) {
    try {
        $gpuOut = & $nvidiaSmi --query-gpu=name --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $gpuOut) {
            $hasNvidia = $true
            Write-Host "  NVIDIA CUDA GPU detected: $($gpuOut.Trim())" -ForegroundColor Green
        }
    } catch {}
}
if (-not $hasNvidia) {
    $adapters = @()
    try {
        $adapters = (Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)
    } catch {}
    $adapterStr = if ($adapters) { ($adapters -join ", ") } else { "None" }
    Write-Host "  Detected display adapter(s): $adapterStr" -ForegroundColor Yellow
    if ($adapterStr -match "Microsoft Basic|Microsoft Remote|Hyper-V|VMware|VirtualBox") {
        Write-Host "  Note: Running inside a VM / Windows Sandbox without NVIDIA CUDA passthrough." -ForegroundColor Yellow
        Write-Host "        Using CPU runtime here. On a real PC with an NVIDIA GPU, CUDA activates automatically." -ForegroundColor Yellow
    } else {
        Write-Host "  No NVIDIA CUDA driver detected — using high-speed AVX2 CPU + ONNX runtime." -ForegroundColor Yellow
    }
}

# Step 3/6: Portable Python 3.12.10 Embeddable Runtime
Show-Step 3 6 "Setting Up Portable Python 3.12 Runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$EmbedZip = Join-Path $env:TEMP "python-3.12.10-embed-amd64.zip"
if (-not (Test-Path $EmbedZip)) {
    Download-WithProgress -Url "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" -OutFile $EmbedZip -Label "Python 3.12.10"
} else {
    Write-Host "  Using cached Python 3.12.10 archive." -ForegroundColor Green
}
Write-Host "  Extracting Python runtime..."
Extract-ZipFast -ZipPath $EmbedZip -DestDir $RuntimeDir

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
New-Item -ItemType Directory -Force -Path (Join-Path $RuntimeDir "Lib\site-packages") | Out-Null

# Step 4/6: Fast Rust Package Installer (uv) — 10-30x faster than pip with parallel progress bars
Show-Step 4 6 "Setting Up Ultra-Fast Package Installer (uv)"
$useUv = $false
if (-not (Test-Path $UvExe)) {
    $UvZip = Join-Path $env:TEMP "uv-x86_64-pc-windows-msvc.zip"
    try {
        if (-not (Test-Path $UvZip)) {
            Download-WithProgress -Url "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $UvZip -Label "uv installer"
        }
        Extract-ZipFast -ZipPath $UvZip -DestDir $RuntimeDir
        if (Test-Path $UvExe) { $useUv = $true }
    } catch {
        Write-Host "  Could not fetch uv ($_); falling back to standard pip." -ForegroundColor Yellow
    }
} else {
    $useUv = $true
}

if (-not $useUv) {
    $GetPip = Join-Path $env:TEMP "get-pip.py"
    if (-not (Test-Path $GetPip)) {
        Download-WithProgress -Url "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip -Label "pip bootstrap"
    }
    & $PyExe $GetPip --no-warn-script-location --quiet
}

# Step 5/6: Install PyTorch + ONNX Runtime + Wooper Dependencies (Parallel with live progress)
Show-Step 5 6 "Installing PyTorch, AI Backends & Wooper Dependencies"
$coreDeps = @(
    "setuptools",
    "wheel",
    "transformers>=4.45.0",
    "safetensors>=0.4.0",
    "gguf>=0.10.0",
    "fastapi>=0.110.0",
    "uvicorn>=0.29.0",
    "rich>=13.7.0",
    "typer>=0.12.0",
    "psutil>=5.9.0",
    "pillow>=10.0.0"
)

if ($useUv) {
    $env:UV_HTTP_TIMEOUT = "120"
    if ($hasNvidia) {
        Write-Host "  Installing CUDA PyTorch (cu128) + ONNX Runtime GPU + Wooper core in parallel..."
        & $UvExe pip install --python $PyExe --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch torchvision onnxruntime-gpu @coreDeps
    } else {
        Write-Host "  Installing CPU PyTorch + ONNX Runtime + Wooper core in parallel..."
        & $UvExe pip install --python $PyExe torch torchvision onnxruntime @coreDeps
    }
    if ($LASTEXITCODE -ne 0) { throw "uv dependency installation failed with exit code $LASTEXITCODE" }
    & $UvExe pip install --python $PyExe --no-deps --no-build-isolation -e $Root
    if ($LASTEXITCODE -ne 0) { throw "uv editable install failed with exit code $LASTEXITCODE" }
} else {
    if ($hasNvidia) {
        & $PyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --no-warn-script-location
        & $PyExe -m pip install onnxruntime-gpu --no-warn-script-location
    } else {
        & $PyExe -m pip install torch torchvision onnxruntime --no-warn-script-location
    }
    & $PyExe -m pip install -e $Root --no-build-isolation --no-warn-script-location
}

# Step 6/6: Finalize
Show-Step 6 6 "Finalizing Installation"
$totalSec = [int]$Sw.Elapsed.TotalSeconds
Write-Host ""
Write-Host ("[####################] 100% | Wooper ready in {0}s! Run 'wooper doctor' or 'wooper serve' from any terminal." -f $totalSec) -ForegroundColor Green
