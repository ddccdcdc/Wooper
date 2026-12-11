#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "=== Wooper All-Inclusive Automated Installer (Linux / macOS) ==="

# 1. Zero-Prerequisite Python 3.10+ Bootstrap
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 not found — installing automatically..."
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip g++
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y python3 python3-pip gcc-c++
    elif command -v pacman >/dev/null 2>&1; then
        sudo pacman -Sy --noconfirm python python-pip gcc
    elif command -v brew >/dev/null 2>&1; then
        brew install python@3.12
    else
        echo "Error: Could not find a supported package manager to install Python 3." >&2
        exit 1
    fi
fi

# 2. Isolated Self-Contained Virtual Environment (default: ~/.wooper/venv)
VENV="${WOOPER_VENV:-$HOME/.wooper/venv}"
if [[ "${1:-}" == "--system" ]]; then
    PY="python3"
else
    if [[ ! -d "$VENV" ]]; then
        echo "Creating isolated Wooper environment at $VENV..."
        python3 -m venv "$VENV" || {
            if command -v apt-get >/dev/null 2>&1; then
                sudo apt-get install -y python3-venv
                python3 -m venv "$VENV"
            fi
        }
    fi
    PY="$VENV/bin/python"
fi

"$PY" -m pip install --upgrade pip --quiet

# 3. Auto-detect GPU vendor (NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, or CPU)
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "NVIDIA GPU detected — installing CUDA PyTorch & ONNX Runtime..."
        "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        "$PY" -m pip install onnxruntime-gpu --quiet
    elif command -v rocminfo >/dev/null 2>&1; then
        echo "AMD ROCm GPU detected — installing ROCm PyTorch..."
        "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
        "$PY" -m pip install onnxruntime --quiet
    else
        echo "Installing PyTorch (Apple MPS / CPU) & ONNX Runtime..."
        "$PY" -m pip install torch torchvision onnxruntime
    fi
fi

# 4. Install Wooper & all runtime dependencies
"$PY" -m pip install -e "$ROOT" --no-build-isolation

# 5. Build native .so libraries if compiler/CUDA toolkit is present
if command -v nvcc >/dev/null 2>&1; then
    echo "Compiling Multi-Arch Wooper Native CUDA Libraries (.so)..."
    GENCODE="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90"
    nvcc -O3 --shared -Xcompiler -fPIC $GENCODE "$ROOT/wooper/native/obt_kernels.cu" -o "$ROOT/wooper/native/wooper_obt.so"
    nvcc -O3 --shared -Xcompiler -fPIC $GENCODE "$ROOT/wooper/native/wooper_llm_core.cu" -o "$ROOT/wooper/native/wooper_llm_core.so"
fi
if command -v g++ >/dev/null 2>&1; then
    echo "Compiling Wooper Pure C++ AVX2/OpenMP CPU Core (.so)..."
    g++ -O3 -shared -fPIC -fopenmp -mavx2 -std=c++17 "$ROOT/wooper/native/wooper_cpu_core.cpp" -o "$ROOT/wooper/native/wooper_cpu_core.so" || true
fi

# 6. Symlink `wooper` to ~/.local/bin for global CLI access
if [[ "${1:-}" != "--system" && -x "$VENV/bin/wooper" ]]; then
    mkdir -p "$HOME/.local/bin"
    ln -sf "$VENV/bin/wooper" "$HOME/.local/bin/wooper"
fi

"$PY" -m wooper doctor
echo "=== Wooper installed and ready! Run 'wooper serve' or 'wooper --help' ==="
