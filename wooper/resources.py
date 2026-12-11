"""
Wooper Resource Manager: Total-Footprint Memory Accounting, Tiered VRAM/RAM
Offload Planning, and Hard OOM Safety Guard (prevents GPU freezes & OS crashes).
"""
from dataclasses import dataclass
from typing import Optional
import psutil
import torch


class InsufficientMemoryError(RuntimeError):
    """Raised when a model exceeds combined safe VRAM + System RAM capacity."""


@dataclass
class HardwareSnapshot:
    gpu_available: bool
    gpu_name: str
    gpu_sm: str
    vram_total_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_avail_gb: float
    cpu_cores: int


@dataclass
class PlacementPlan:
    tier: str  # "FULL_GPU" | "HYBRID_VRAM_RAM" | "STAGED_DIFFUSION_OFFLOAD"
    weight_gb: float
    runtime_overhead_gb: float
    total_required_gb: float
    gpu_budget_gb: float
    ram_spill_gb: float
    gpu_fraction: float
    n_gpu_layers: int  # for GGUF / llama.cpp
    use_stage_offload: bool  # for multi-component diffusion (CLIP/Qwen + DiT + VAE)
    summary: str


class ResourceManager:
    CUDA_CONTEXT_RESERVE_GB = 0.45
    VRAM_DISPLAY_HEADROOM_FRAC = 0.12
    VRAM_MIN_HEADROOM_GB = 0.65
    OS_RAM_RESERVE_GB = 1.00

    def snapshot(self) -> HardwareSnapshot:
        vm = psutil.virtual_memory()
        ram_total = vm.total / (1024 ** 3)
        ram_avail = vm.available / (1024 ** 3)
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            cap = torch.cuda.get_device_capability(0)
            return HardwareSnapshot(
                gpu_available=True,
                gpu_name=torch.cuda.get_device_name(0),
                gpu_sm=f"sm_{cap[0]}{cap[1]}",
                vram_total_gb=total_b / (1024 ** 3),
                vram_free_gb=free_b / (1024 ** 3),
                ram_total_gb=ram_total,
                ram_avail_gb=ram_avail,
                cpu_cores=psutil.cpu_count(logical=True) or 4,
            )
        return HardwareSnapshot(
            gpu_available=False,
            gpu_name="CPU Only",
            gpu_sm="none",
            vram_total_gb=0.0,
            vram_free_gb=0.0,
            ram_total_gb=ram_total,
            ram_avail_gb=ram_avail,
            cpu_cores=psutil.cpu_count(logical=True) or 4,
        )

    def estimate_runtime_overhead_gb(
        self,
        task: str,
        context_length: int = 2048,
        num_layers: int = 24,
        kv_heads: int = 4,
        head_dim: int = 128,
    ) -> float:
        """
        Accounts for total non-weight memory:
          - CUDA context & kernel scratchpad (~0.45 GB)
          - KV Cache (LLM/VLM) or Latent/UNet/DiT activation buffers (Diffusion)
        """
        if task == "text-to-image":
            # Diffusion activations + VAE decode scratchpad
            return self.CUDA_CONTEXT_RESERVE_GB + 1.10
        # LLM / VLM KV cache (FP16 K + V) + activation buffer
        kv_bytes = 2 * num_layers * kv_heads * head_dim * context_length * 2
        act_gb = 0.35 if task == "vlm" else 0.20
        return self.CUDA_CONTEXT_RESERVE_GB + (kv_bytes / (1024 ** 3)) + act_gb

    def plan_placement(
        self,
        weight_bytes: int,
        task: str = "llm",
        total_layers: int = 32,
        context_length: int = 2048,
        peak_stage_bytes: Optional[int] = None,
    ) -> PlacementPlan:
        """
        Balances model placement across GPU VRAM and pinned System RAM.
        Triggers InsufficientMemoryError if total required memory exceeds safe VRAM + RAM!
        """
        snap = self.snapshot()
        weight_gb = weight_bytes / (1024 ** 3)
        overhead_gb = self.estimate_runtime_overhead_gb(task=task, context_length=context_length, num_layers=total_layers)

        # For staged diffusion pipelines (Text Encoder -> DiT -> VAE), peak active VRAM
        # is the largest single stage + overhead, while inactive stages stay in RAM/mmap.
        effective_active_gb = (peak_stage_bytes / (1024 ** 3)) if peak_stage_bytes else weight_gb
        total_required_gb = effective_active_gb + overhead_gb

        vram_headroom = max(snap.vram_total_gb * self.VRAM_DISPLAY_HEADROOM_FRAC, self.VRAM_MIN_HEADROOM_GB)
        usable_vram = max(0.0, snap.vram_free_gb - vram_headroom) if snap.gpu_available else 0.0
        usable_ram = max(0.0, snap.ram_avail_gb - self.OS_RAM_RESERVE_GB)

        # Hard OOM Safety Guard!
        if total_required_gb > (usable_vram + usable_ram):
            raise InsufficientMemoryError(
                f"Cannot run model safely: requires {total_required_gb:.2f} GB "
                f"(active weights {effective_active_gb:.2f} GB + runtime overhead {overhead_gb:.2f} GB), "
                f"but safe capacity is only {usable_vram + usable_ram:.2f} GB "
                f"(Usable VRAM: {usable_vram:.2f} GB, Usable System RAM: {usable_ram:.2f} GB). "
                f"Close background apps or use a smaller quantization (e.g. --bits 4)."
            )

        # Case 1: Full GPU placement (with staged offload for multi-component diffusion if needed)
        if task == "text-to-image" and (weight_gb + overhead_gb) > usable_vram:
            # Stage-by-stage GPU execution (Text Encoder -> Diffusion -> VAE) with CPU/RAM offload!
            gpu_budget = max(0.5, usable_vram - overhead_gb)
            ram_spill = max(0.0, weight_gb - gpu_budget)
            return PlacementPlan(
                tier="STAGED_DIFFUSION_OFFLOAD",
                weight_gb=weight_gb,
                runtime_overhead_gb=overhead_gb,
                total_required_gb=total_required_gb,
                gpu_budget_gb=gpu_budget,
                ram_spill_gb=ram_spill,
                gpu_fraction=min(1.0, gpu_budget / max(effective_active_gb, 1e-6)),
                n_gpu_layers=-1,
                use_stage_offload=True,
                summary=(
                    f"STAGED_DIFFUSION_OFFLOAD | Total weights: {weight_gb:.2f} GB, "
                    f"Peak stage: {effective_active_gb:.2f} GB + {overhead_gb:.2f} GB overhead | "
                    f"Safe VRAM budget: {usable_vram:.2f} GB | Offloading inactive stages to System RAM"
                ),
            )

        if total_required_gb <= usable_vram:
            return PlacementPlan(
                tier="FULL_GPU",
                weight_gb=weight_gb,
                runtime_overhead_gb=overhead_gb,
                total_required_gb=total_required_gb,
                gpu_budget_gb=usable_vram - overhead_gb,
                ram_spill_gb=0.0,
                gpu_fraction=1.0,
                n_gpu_layers=-1,  # all layers on GPU
                use_stage_offload=False,
                summary=(
                    f"FULL_GPU | Weights: {weight_gb:.2f} GB + Overhead: {overhead_gb:.2f} GB = "
                    f"{total_required_gb:.2f} GB <= Safe VRAM ({usable_vram:.2f} GB)"
                ),
            )

        # Case 2: Hybrid VRAM + Pinned System RAM Spillover!
        gpu_weight_budget = max(0.0, usable_vram - overhead_gb)
        gpu_frac = min(1.0, gpu_weight_budget / max(weight_gb, 1e-6))
        n_gpu_layers = max(0, int(total_layers * gpu_frac))
        ram_spill = max(0.0, weight_gb - gpu_weight_budget)
        return PlacementPlan(
            tier="HYBRID_VRAM_RAM",
            weight_gb=weight_gb,
            runtime_overhead_gb=overhead_gb,
            total_required_gb=total_required_gb,
            gpu_budget_gb=gpu_weight_budget,
            ram_spill_gb=ram_spill,
            gpu_fraction=gpu_frac,
            n_gpu_layers=n_gpu_layers,
            use_stage_offload=True,
            summary=(
                f"HYBRID_VRAM_RAM | Weights: {weight_gb:.2f} GB + Overhead: {overhead_gb:.2f} GB | "
                f"VRAM: {gpu_weight_budget:.2f} GB ({gpu_frac*100:.0f}%, ~{n_gpu_layers}/{total_layers} layers) | "
                f"Spill to Pinned RAM: {ram_spill:.2f} GB"
            ),
        )
