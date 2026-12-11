# Wooper

<p align="center">
  <img src="assets/wooper_logo_original.png" alt="Wooper Logo" width="180" />
</p>

**Wooper** is a universal AI inference engine and server built around the `.woop` (Ortho-BitTensor) format. It converts models from standard formats into `.woop` and executes them through native C++/CUDA and C++ CPU cores, automatically balancing memory across GPU VRAM and system RAM.

## Installation

No pre-installed Python, C++ compiler, or CUDA toolkit is required — the installer sets up everything automatically (Python, isolated virtual environment, GPU/CPU runtime, and CLI `PATH`):

**Windows:**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1
```

**Linux / macOS:**
```bash
bash ./scripts/install.sh
```

## Usage

Check your environment and GPU setup:
```bash
wooper doctor
```

Convert any model (Safetensors, HuggingFace, PyTorch, GGUF, or ONNX) to `.woop`:
```bash
wooper convert /path/to/model --name my-model
```

Run a model from the command line:
```bash
wooper run my-model --prompt "Hello!"
```

Start the inference server:
```bash
wooper serve --port 11435
```

## License

MIT License — see [LICENSE](LICENSE).
