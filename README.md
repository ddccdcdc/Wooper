# Wooper

<p align="center">
  <img src="assets/wooper_logo_original.png" alt="Wooper Logo" width="180" />
</p>

**Wooper (`v0.3.4`)** is a standalone, universal AI inference engine and server built around the `.woop` (Ortho-BitTensor) format. It runs models through native C++/CUDA and C++ CPU cores while automatically balancing memory across GPU VRAM and system RAM — with **no system Python, Visual C++ Redistributable, C++ compiler, or CUDA toolkit required**.

---

## Download & Installation

### Option 1: Standalone `wooper.exe` (Windows — Zero Prerequisites)
1. Download the repository or release archive from [GitHub Releases](https://github.com/ddccdcdc/Wooper/releases) (or clone via `git clone https://github.com/ddccdcdc/Wooper.git`).
2. Run `wooper.exe` directly from the `Wooper` folder — on first launch it automatically installs the Microsoft Visual C++ Redistributable (if missing), builds its self-contained private runtime inside `Wooper/runtime/`, and registers `wooper` globally on your User `PATH`:
```powershell
.\wooper.exe doctor
```
After first launch, open any terminal and run `wooper` globally (e.g. `wooper serve`, `wooper doctor`, `wooper update`).

### Option 2: Automated Installer (Windows / Linux / macOS)

**Windows (PowerShell):**
```powershell
git clone https://github.com/ddccdcdc/Wooper.git
cd Wooper
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1
```

**Linux / macOS:**
```bash
git clone https://github.com/ddccdcdc/Wooper.git
cd Wooper
bash ./scripts/install.sh
```

---

## Commands Reference

| Command | Description | Example |
|---|---|---|
| `wooper doctor` | Check GPU, driver, native C++/CUDA engines, and memory | `wooper.exe doctor` |
| `wooper serve [model]` | Start the inference server (optionally pre-loading a model) | `wooper serve ./model.onnx --port 11435` |
| `wooper convert` | Convert Safetensors, HF, PyTorch, GGUF, or ONNX to `.woop` | `wooper convert ./model --name my-model --bits 8` |
| `wooper run` | Run any model (chat, prompt, ONNX background removal, OCR, image gen) | `wooper run u2netp.onnx -i photo.jpg -o out.png` |
| `wooper load` | Pre-load a model into a running server (`--pin` prevents eviction) | `wooper.exe load my-model --pin` |
| `wooper unload` | Unload one or all resident models from the server | `wooper.exe unload --all` |
| `wooper list` | List all `.woop` models in the local registry | `wooper.exe list` |
| `wooper ps` | Show live GPU VRAM, system RAM, and loaded models | `wooper.exe ps` |
| `wooper show` | Inspect metadata and compression stats of a model | `wooper.exe show my-model` |
| `wooper rm` | Remove a model from the local registry | `wooper.exe rm my-model` |
| `wooper bench` | Benchmark native CUDA OBT-4 / OBT-8 Tensor Cores vs FP16/FP32 | `wooper.exe bench --size 4096` |
| `wooper config` | Generate (`init`) or inspect (`show`) enterprise server config | `wooper.exe config init` |
| `wooper update` | Check for Wooper (GitHub) & library updates and upgrade (`--apply`) | `wooper.exe update --apply` |
| `wooper --version` | Print the installed Wooper version | `wooper.exe --version` |

### Server API Endpoints (`wooper serve`)
- `POST /v1/chat/completions` (OpenAI-compatible JSON & SSE `stream: true`)
- `POST /v1/completions`
- `POST /v1/images/generations`
- `GET /v1/models`
- `POST /api/convert`, `POST /api/load`, `POST /api/unload`, `GET /api/tags`, `GET /api/ps`, `GET /api/system`
- `GET /metrics` (Prometheus), `GET /health/live`, `GET /health/ready`

---

## License

MIT License — see [LICENSE](LICENSE).
