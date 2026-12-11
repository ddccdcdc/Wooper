"""
Wooper Automated Setup, System Doctor, and Component Update Manager.
Checks live PyPI versions for core libraries + NVIDIA GPU driver/CUDA compatibility,
notifies the user of exact `old -> new` version transitions on launch, and upgrades cleanly.
"""
import importlib.metadata as importlib_meta
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Any
import torch

from . import __version__
from .native.engine import is_cuda_engine_available

TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "diffusers",
    "accelerate",
    "safetensors",
    "gguf",
    "fastapi",
    "uvicorn",
    "rich",
    "typer",
    "psutil",
]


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
        if pkg == "torch":
            # Protect CUDA-matched PyTorch builds from accidental CPU-only downgrade
            continue
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", pkg]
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
    for pkg in TRACKED_PACKAGES:
        try:
            importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            missing.append(pkg)
    return {
        "wooper_version": __version__,
        "native_cuda_dll": is_cuda_engine_available(),
        "gpu": snap.gpu_name,
        "gpu_sm": snap.gpu_sm,
        "driver": drv["driver"],
        "cuda_runtime": drv["cuda_runtime"],
        "vram_gb": f"{snap.vram_free_gb:.2f} / {snap.vram_total_gb:.2f} GB free",
        "ram_gb": f"{snap.ram_avail_gb:.2f} / {snap.ram_total_gb:.2f} GB avail",
        "missing_packages": missing,
        "status": "HEALTHY" if (is_cuda_engine_available() and not missing) else "NEEDS_SETUP",
    }
