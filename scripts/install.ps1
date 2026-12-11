param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "=== Wooper All-Inclusive Automated Installer (Windows) ==="

# Delegate directly to the zero-prerequisite embedded runtime + VC++ Redist + global PATH setup!
$argsList = @()
if ($Force) { $argsList += "-Force" }
& (Join-Path $PSScriptRoot "setup_embedded_runtime.ps1") @argsList

& (Join-Path $Root "wooper.exe") doctor
Write-Host "=== Wooper installed globally! Open any terminal and run 'wooper serve' or 'wooper --help' ==="
