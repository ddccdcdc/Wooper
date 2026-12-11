"""
Wooper Universal Hardware Abstraction Layer:
Auto-detects NVIDIA CUDA (Turing SM 7.5 through Blackwell SM 10.0+), AMD ROCm,
Apple Silicon MPS, Intel XPU, or CPU-only environments, and locates CUDA/compiler
toolkits dynamically with zero machine-specific hardcoded paths.
"""
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import torch


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    accelerator: str   # "cuda" | "rocm" | "mps" | "xpu" | "cpu"
    device_name: str
    compute_cap: str   # e.g. "sm_75", "sm_89", "sm_90", "mps", "cpu"
    supports_obt_cuda: bool
    recommended_torch_index: str


def find_cuda_bin_dir() -> Optional[Path]:
    """Dynamically locate CUDA toolkit bin directory on any Windows/Linux machine."""
    env_cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if env_cuda:
        p = Path(env_cuda) / "bin"
        if p.is_dir():
            return p
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parent
    if os.name == "nt":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.is_dir():
            vers = sorted(base.glob("v*"), reverse=True)
            for v in vers:
                if (v / "bin").is_dir():
                    return v / "bin"
    else:
        for cand in (Path("/usr/local/cuda/bin"), Path("/opt/cuda/bin")):
            if cand.is_dir():
                return cand
    return None


def detect_hardware() -> HardwareProfile:
    os_name = platform.system()
    arch = platform.machine()

    # 1. NVIDIA CUDA or AMD ROCm (PyTorch exposes ROCm via torch.version.hip)
    if torch.cuda.is_available():
        is_rocm = getattr(torch.version, "hip", None) is not None
        if is_rocm:
            return HardwareProfile(
                os_name=os_name,
                arch=arch,
                accelerator="rocm",
                device_name=torch.cuda.get_device_name(0),
                compute_cap="rocm",
                supports_obt_cuda=False,
                recommended_torch_index="https://download.pytorch.org/whl/rocm6.2",
            )
        major, minor = torch.cuda.get_device_capability(0)
        sm = f"sm_{major}{minor}"
        # Native OBT INT4/INT8 MMA Tensor Core kernels require SM >= 7.5 (Turing+)
        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            accelerator="cuda",
            device_name=torch.cuda.get_device_name(0),
            compute_cap=sm,
            supports_obt_cuda=(major > 7 or (major == 7 and minor >= 5)),
            recommended_torch_index="https://download.pytorch.org/whl/cu128",
        )

    # 2. Apple Silicon MPS
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            accelerator="mps",
            device_name="Apple Silicon GPU (MPS)",
            compute_cap="mps",
            supports_obt_cuda=False,
            recommended_torch_index="https://pypi.org/simple",
        )

    # 3. Intel XPU
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            accelerator="xpu",
            device_name="Intel XPU",
            compute_cap="xpu",
            supports_obt_cuda=False,
            recommended_torch_index="https://download.pytorch.org/whl/xpu",
        )

    # 4. Pre-PyTorch-CUDA detection via nvidia-smi / rocminfo (for automated installer)
    if shutil.which("nvidia-smi"):
        try:
            name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=3
            ).strip().splitlines()[0]
            return HardwareProfile(
                os_name=os_name,
                arch=arch,
                accelerator="cuda",
                device_name=f"{name} (CUDA PyTorch needed)",
                compute_cap="cuda_unconfigured",
                supports_obt_cuda=False,
                recommended_torch_index="https://download.pytorch.org/whl/cu128",
            )
        except Exception:
            pass

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        accelerator="cpu",
        device_name=platform.processor() or "CPU",
        compute_cap="cpu",
        supports_obt_cuda=False,
        recommended_torch_index="https://download.pytorch.org/whl/cpu",
    )
