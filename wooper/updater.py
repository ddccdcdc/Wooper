"""
Wooper Automated Setup, System Doctor, and Component Update Manager.
Checks live PyPI versions for core libraries + NVIDIA GPU driver/CUDA compatibility,
notifies the user of exact `old -> new` version transitions on launch, and upgrades cleanly.
"""
import importlib.metadata as importlib_meta
import io
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Any
import torch

from . import __version__
from .native.engine import is_cuda_engine_available

WOOPER_GITHUB_REPO = "ddccdcdc/Wooper"

CORE_PACKAGES = [
    "torch",
    "transformers",
    "safetensors",
    "gguf",
    "fastapi",
    "uvicorn",
    "rich",
    "typer",
    "psutil",
]

TRACKED_PACKAGES = CORE_PACKAGES + [
    "diffusers",
    "accelerate",
]


def _pip_install_cmd(*args: str) -> List[str]:
    """Use bundled ultra-fast uv.exe if present in private runtime, else standard pip."""
    uv_exe = Path(sys.executable).resolve().parent / ("uv.exe" if sys.platform == "win32" else "uv")
    if uv_exe.exists():
        return [str(uv_exe), "pip", "install", "--python", sys.executable, *args]
    return [sys.executable, "-m", "pip", "install", *args]


def _ensure_os_ssl():
    """Use OS certificate store (e.g. Windows SChannel) via truststore when available."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass


def _fetch_wooper_latest_release(timeout: float = 2.5) -> str | None:
    """Checks the Wooper GitHub repository for the latest release version tag."""
    _ensure_os_ssl()
    try:
        url = f"https://api.github.com/repos/{WOOPER_GITHUB_REPO}/releases/latest"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": f"Wooper/{__version__}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            tag = str(data.get("tag_name", "")).lstrip("vV").strip()
            return tag or None
    except Exception:
        return None


def get_nvidia_driver_info() -> Dict[str, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 2:
            return {"gpu": parts[0], "driver": parts[1], "cuda_runtime": torch.version.cuda or "none"}
    except Exception:
        pass
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "driver": "Unknown",
        "cuda_runtime": torch.version.cuda or "none",
    }


def _fetch_pypi_latest(pkg: str, timeout: float = 2.0) -> str | None:
    _ensure_os_ssl()
    try:
        url = f"https://pypi.org/pypi/{pkg}/json"
        req = urllib.request.Request(url, headers={"User-Agent": f"Wooper/{__version__}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("info", {}).get("version")
    except Exception:
        return None


def _parse_ver(v: str):
    nums = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums[:3])


def check_updates(online: bool = True, timeout: float = 2.0) -> Dict[str, Any]:
    """
    Checks installed versions of tracked libraries and GPU driver.
    Returns exact `old -> new` upgrade list when online PyPI lookup succeeds.
    """
    driver = get_nvidia_driver_info()
    installed = {}
    updates = []

    if online:
        latest_wooper = _fetch_wooper_latest_release(timeout=timeout)
        if latest_wooper and _parse_ver(latest_wooper) > _parse_ver(__version__):
            updates.append({"component": "wooper (GitHub)", "current": __version__, "latest": latest_wooper})

    for pkg in TRACKED_PACKAGES:
        try:
            ver = importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            ver = "not-installed"
        installed[pkg] = ver
        if online and ver != "not-installed":
            latest = _fetch_pypi_latest(pkg, timeout=timeout)
            if latest and _parse_ver(latest) > _parse_ver(ver):
                updates.append({"component": pkg, "current": ver, "latest": latest})

    return {
        "wooper_version": __version__,
        "cuda_engine_loaded": is_cuda_engine_available(),
        "gpu_driver": driver,
        "installed": installed,
        "updates_available": updates,
    }


def apply_updates(components: List[str] | None = None) -> Dict[str, Any]:
    """Upgrades outdated components cleanly via pip and reports exact version transitions."""
    report = check_updates(online=True, timeout=3.0)
    targets = report["updates_available"]
    if components:
        comp_set = set(components)
        targets = [u for u in targets if u["component"] in comp_set]

    upgraded = []
    failed = []
    for item in targets:
        pkg = item["component"]
        if pkg == "wooper (GitHub)":
            repo_root = Path(__file__).resolve().parent.parent
            if (repo_root / ".git").exists() and shutil.which("git"):
                proc = subprocess.run(["git", "-C", str(repo_root), "pull", "--ff-only", "origin", "main"], capture_output=True, text=True)
                if proc.returncode == 0:
                    upgraded.append(item)
                else:
                    failed.append({**item, "error": proc.stderr[-300:]})
            else:
                try:
                    _ensure_os_ssl()
                    zip_url = f"https://github.com/{WOOPER_GITHUB_REPO}/archive/refs/heads/main.zip"
                    req = urllib.request.Request(zip_url, headers={"User-Agent": f"Wooper/{__version__}"})
                    with urllib.request.urlopen(req, timeout=30.0) as resp:
                        raw_zip = resp.read()
                    # Clean up any leftover .old binaries from a previous self-update
                    for stale in repo_root.rglob("*.old"):
                        try:
                            stale.unlink()
                        except Exception:
                            pass
                    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
                        prefix = zf.namelist()[0].split("/")[0] + "/"
                        for member in zf.infolist():
                            if member.is_dir() or not member.filename.startswith(prefix):
                                continue
                            rel = member.filename[len(prefix):]
                            if not rel or rel.startswith("runtime/"):
                                continue
                            dest = repo_root / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(member) as src_f:
                                new_bytes = src_f.read()
                            # Skip writing if file is already identical (avoids touching locked DLLs/EXEs)
                            if dest.exists():
                                try:
                                    if dest.read_bytes() == new_bytes:
                                        continue
                                except Exception:
                                    pass
                            try:
                                dest.write_bytes(new_bytes)
                            except PermissionError:
                                # Windows allows renaming a loaded .dll/.exe so the new version can take its place
                                backup = dest.with_name(dest.name + ".old")
                                try:
                                    if backup.exists():
                                        backup.unlink()
                                except Exception:
                                    pass
                                dest.rename(backup)
                                dest.write_bytes(new_bytes)
                    subprocess.run(
                        _pip_install_cmd("-e", str(repo_root), "--no-build-isolation", "--no-deps"),
                        capture_output=True,
                        text=True,
                    )
                    upgraded.append(item)
                except Exception as exc:
                    failed.append({**item, "error": str(exc)[-300:]})
            continue
        if pkg == "torch":
            # Protect CUDA-matched PyTorch builds from accidental CPU-only downgrade
            continue
        cmd = _pip_install_cmd("--upgrade", pkg)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            upgraded.append(item)
        else:
            failed.append({**item, "error": proc.stderr[-300:]})

    return {"upgraded": upgraded, "failed": failed}


def run_doctor() -> Dict[str, Any]:
    """Full environment health check for Wooper (GPU, CUDA, Native DLL, Packages, RAM)."""
    from .resources import ResourceManager
    rm = ResourceManager()
    snap = rm.snapshot()
    drv = get_nvidia_driver_info()
    missing = []
    for pkg in CORE_PACKAGES:
        try:
            importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            missing.append(pkg)
    cuda_ok = is_cuda_engine_available()
    if missing:
        status = "NEEDS_SETUP"
    elif cuda_ok:
        status = "HEALTHY (CUDA)"
    else:
        status = "HEALTHY (CPU)"
    return {
        "wooper_version": __version__,
        "native_cuda_dll": cuda_ok,
        "gpu": snap.gpu_name,
        "gpu_sm": snap.gpu_sm,
        "driver": drv["driver"],
        "cuda_runtime": drv["cuda_runtime"],
        "vram_gb": f"{snap.vram_free_gb:.2f} / {snap.vram_total_gb:.2f} GB free",
        "ram_gb": f"{snap.ram_avail_gb:.2f} / {snap.ram_total_gb:.2f} GB avail",
        "missing_packages": missing,
        "status": status,
    }
