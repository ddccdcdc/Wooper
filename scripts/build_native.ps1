param(
    [switch]$SingleArch
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Src1 = Join-Path $Root "wooper\native\obt_kernels.cu"
$Out1 = Join-Path $Root "wooper\native\wooper_obt.dll"
$Src2 = Join-Path $Root "wooper\native\wooper_llm_core.cu"
$Out2 = Join-Path $Root "wooper\native\wooper_llm_core.dll"

$vc = Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter "cl.exe" -ErrorAction SilentlyContinue |
      Where-Object { $_.FullName -like "*Hostx64\x64*" } | Select-Object -First 1 -ExpandProperty DirectoryName
$nvccCmd = Get-Command nvcc -ErrorAction Stop
$cuda = Split-Path -Parent $nvccCmd.Source
$env:PATH = "$cuda;$vc;C:\Windows\System32;C:\Windows"

# Multi-architecture fatbinary: Turing (75), Ampere (80/86), Ada (89), Hopper (90) + PTX forward-compat (Blackwell 100+)
if ($SingleArch) {
    $gencode = @("-arch=native")
} else {
    $gencode = @(
        "-gencode", "arch=compute_75,code=sm_75",
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_86,code=sm_86",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_90,code=sm_90",
        "-gencode", "arch=compute_90,code=compute_90"
    )
}

Write-Host "Building Multi-Arch Wooper Native OBT Engine ($Out1)..."
& nvcc -O3 --shared -allow-unsupported-compiler @gencode $Src1 -o $Out1
Write-Host "Building Multi-Arch Wooper Pure C++/CUDA LLM Core ($Out2)..."
& nvcc -O3 --shared -allow-unsupported-compiler @gencode $Src2 -o $Out2
Write-Host "All Multi-Architecture CUDA engines built successfully (SM 7.5 -> 9.0 + PTX 10.0+)!"
