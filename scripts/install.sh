#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "=== Wooper Universal Automated Installer (Linux / macOS) ==="

PY="python3"
if [[ "${1:-}" == "--venv" ]]; then
    VENV="$ROOT/.venv"
    if [[ ! -d "$VENV" ]]; then
        echo "Creating isolated virtual environment at $VENV..."
        python3 -m venv "$VENV"
    fi
    PY="$VENV/bin/python"
fi

# Auto-detect GPU vendor (NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, or CPU)
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "NVIDIA GPU detected — installing CUDA PyTorch..."
        "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    elif command -v rocminfo >/dev/null 2>&1; then
        echo "AMD ROCm GPU detected — installing ROCm PyTorch..."
        "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
    else
        echo "Installing PyTorch (Apple MPS / CPU)..."
        "$PY" -m pip install torch torchvision
    fi
fi

"$PY" -m pip install -e "$ROOT" --no-build-isolation

if command -v nvcc >/dev/null 2>&1; then
    echo "Compiling Multi-Arch Wooper Native CUDA Libraries (.so)..."
    GENCODE="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90"
    nvcc -O3 --shared -Xcompiler -fPIC $GENCODE "$ROOT/wooper/native/obt_kernels.cu" -o "$ROOT/wooper/native/wooper_obt.so"
    nvcc -O3 --shared -Xcompiler -fPIC $GENCODE "$ROOT/wooper/native/wooper_llm_core.cu" -o "$ROOT/wooper/native/wooper_llm_core.so"
fi

"$PY" -m wooper doctor
echo "=== Wooper installed and ready! Run 'wooper serve' or 'wooper --help' ==="
