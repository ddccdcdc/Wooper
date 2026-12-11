"""
Universal Image Generation Runner for Wooper:
Supports FLUX / FLUX-3 Klein / SD3 / SDXL GGUF models via native CUDA
`stable-diffusion.cpp` (`sd-cli.exe` or `stable_diffusion_cpp`) with automatic
stage-balanced VRAM/RAM offloading (`--offload-to-cpu`, `--clip-on-cpu`, `--vae-tiling`)
so large 6GB+ pipelines run smoothly on 8GB GPUs without ever freezing the system!
"""
import os
import time
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional
from ..resources import PlacementPlan


def _find_sd_cli() -> Optional[Path]:
    env_bin = os.environ.get("WOOPER_SD_CLI")
    candidates = [
        Path(env_bin) if env_bin else None,
        Path.home() / ".wooper" / "bin" / ("sd-cli.exe" if os.name == "nt" else "sd-cli"),
        Path(shutil.which("sd-cli") or "") if shutil.which("sd-cli") else None,
        Path(shutil.which("sd") or "") if shutil.which("sd") else None,
    ]
    for c in candidates:
        if c and c.is_file():
            return c
    return None


class ImageGenRunner:
    def __init__(self, model_meta: Dict[str, Any], plan: PlacementPlan):
        self.meta = model_meta
        self.plan = plan

    def generate(
        self,
        prompt: str,
        output_path: str | Path,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        cfg_scale: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        sd_cli = _find_sd_cli()
        diffusion_model = self.meta.get("diffusion_model") or self.meta.get("main_gguf")
        text_encoder = self.meta.get("text_encoder")
        vae = self.meta.get("vae")

        if sd_cli is not None and diffusion_model:
            cmd = [
                str(sd_cli),
                "--diffusion-model", str(diffusion_model),
                "-p", prompt,
                "-o", str(out_p),
                "-W", str(width),
                "-H", str(height),
                "--steps", str(steps),
                "--cfg-scale", str(cfg_scale),
                "-s", str(seed),
                "--diffusion-fa",
                "--linear-type", "i8",
                "--mmap",
            ]
            if text_encoder:
                # FLUX-3 / Klein uses Qwen3-VL / LLM text encoder flag `--llm`
                if "qwen" in Path(text_encoder).name.lower():
                    cmd.extend(["--llm", str(text_encoder)])
                else:
                    cmd.extend(["--t5xxl", str(text_encoder)])
            if vae:
                cmd.extend(["--vae", str(vae)])

            # Apply Wooper's Tiered VRAM/RAM Offload Plan automatically!
            if self.plan.use_stage_offload or self.plan.tier != "FULL_GPU":
                cmd.extend(["--offload-to-cpu"])
                if width >= 1024 or height >= 1024:
                    cmd.extend(["--vae-tiling"])

            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            dt = time.perf_counter() - t0
            if proc.returncode != 0 or not out_p.exists():
                raise RuntimeError(
                    f"sd-cli failed (code {proc.returncode}):\nSTDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
                )
            return {
                "output_image": str(out_p.resolve()),
                "width": width,
                "height": height,
                "steps": steps,
                "elapsed_sec": round(dt, 2),
                "backend": "sd_cpp_cuda",
                "placement_tier": self.plan.tier,
            }

        # Fallback to Python stable_diffusion_cpp library
        from stable_diffusion_cpp import StableDiffusion
        sd_kwargs = {
            "diffusion_model_path": str(diffusion_model),
            "offload_params_to_cpu": self.plan.use_stage_offload,
            "vae_tiling": True,
        }
        if vae:
            sd_kwargs["vae_path"] = str(vae)
        if text_encoder:
            sd_kwargs["llm_path"] = str(text_encoder)
        sd = StableDiffusion(**sd_kwargs)
        imgs = sd.generate_image(prompt=prompt, width=width, height=height, sample_steps=steps, cfg_scale=cfg_scale, seed=seed)
        imgs[0].save(str(out_p))
        dt = time.perf_counter() - t0
        return {
            "output_image": str(out_p.resolve()),
            "width": width,
            "height": height,
            "steps": steps,
            "elapsed_sec": round(dt, 2),
            "backend": "stable_diffusion_cpp_py",
            "placement_tier": self.plan.tier,
        }
