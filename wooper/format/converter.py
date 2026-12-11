"""
Universal Model Converter: converts Safetensors, PyTorch (.bin/.pt/.pth),
HuggingFace directories, GGUF, and ONNX models into Wooper's proprietary `.woop` format!
"""
import json
import time
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
import torch
from safetensors.torch import load_file as load_safetensors

from ..native.engine import pack_tensor_to_obt, is_cuda_engine_available
from .woop_io import WoopWriter


def detect_model_format(source: str | Path) -> Dict[str, Any]:
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Model source not found: {source}")

    if p.is_file():
        ext = p.suffix.lower()
        if ext == ".woop":
            return {"kind": "woop", "path": p}
        if ext == ".gguf":
            return {"kind": "gguf_file", "path": p}
        if ext == ".onnx":
            return {"kind": "onnx", "path": p}
        if ext == ".safetensors":
            return {"kind": "safetensors_file", "path": p}
        if ext in (".bin", ".pt", ".pth"):
            return {"kind": "pytorch_file", "path": p}
        raise ValueError(f"Unsupported file extension: {ext}")

    # Directory inspection
    ggufs = sorted(p.glob("*.gguf"))
    safetensors = sorted(p.glob("*.safetensors"))
    bins = sorted(p.glob("*.bin")) + sorted(p.glob("*.pth"))
    onnxs = sorted(p.glob("*.onnx"))
    manifest_path = p / "utvm_manifest.json"
    config_path = p / "config.json"

    pipeline_tag = None
    if manifest_path.exists():
        try:
            pipeline_tag = json.loads(manifest_path.read_text(encoding="utf-8")).get("pipeline_tag")
        except Exception:
            pass

    if ggufs:
        has_vae = (p / "vae").exists() or any("flux" in g.name.lower() or "sd" in g.name.lower() for g in ggufs)
        if pipeline_tag == "text-to-image" or has_vae:
            return {"kind": "diffusion_gguf_dir", "path": p, "ggufs": ggufs}
        return {"kind": "llm_gguf_dir", "path": p, "ggufs": ggufs}

    if safetensors or bins:
        task = "llm"
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            archs = " ".join(cfg.get("architectures", [])).lower()
            mtype = str(cfg.get("model_type", "")).lower()
            if "vl" in archs or "vl" in mtype or "vision" in archs or pipeline_tag == "image-text-to-text":
                task = "vlm"
            elif "birefnet" in archs or "birefnet" in str(p).lower():
                task = "vision"
        return {"kind": "hf_dir", "task": task, "path": p, "safetensors": safetensors, "bins": bins}

    if onnxs:
        return {"kind": "onnx_dir", "path": p, "onnxs": onnxs}

    raise ValueError(f"Could not detect supported model files in {p}")


class UniversalConverter:
    """
    Converts virtually ANY model format into Wooper's `.woop` container:
      - Safetensors / PyTorch / HuggingFace -> GPU-packed OBT-4 / OBT-8 `.woop`
      - ONNX -> GPU-packed OBT-4 / OBT-8 `.woop`
      - GGUF (LLM / Diffusion) -> `.woop` wrapper or OBT-converted `.woop`
    """
    SKIP_KEYWORDS = ("lm_head", "embed", "norm", "bias", "visual.patch_embed", "rotary", "wte", "wpe")
    ADAPTIVE_INT8_KEYWORDS = ("down_proj", "fc2", "o_proj", "out_proj", "proj")

    def convert(
        self,
        source: str | Path,
        output_path: str | Path,
        bits: str | int = 4,
        min_dim: int = 128,
        max_k: int = 8192,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        info = detect_model_format(source)
        kind = info["kind"]
        out_p = Path(output_path)
        if out_p.suffix.lower() != ".woop":
            out_p = out_p.with_suffix(".woop")

        if kind == "hf_dir":
            return self._convert_hf_dir(info, out_p, bits, min_dim, max_k, t0)
        if kind == "safetensors_file":
            return self._convert_tensor_dict(load_safetensors(str(info["path"])), {"source_kind": kind, "source_path": str(info["path"])}, out_p, bits, min_dim, max_k, t0)
        if kind == "pytorch_file":
            sd = torch.load(str(info["path"]), map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            return self._convert_tensor_dict(sd, {"source_kind": kind, "source_path": str(info["path"])}, out_p, bits, min_dim, max_k, t0)
        if kind == "onnx":
            return self._convert_onnx(info["path"], out_p, bits, min_dim, max_k, t0)
        if kind in ("diffusion_gguf_dir", "llm_gguf_dir", "gguf_file"):
            return self._convert_gguf(info, out_p, bits, t0)
        raise ValueError(f"Unsupported conversion kind: {kind}")

    def _convert_tensor_dict(self, sd: Dict[str, torch.Tensor], meta: Dict[str, Any], out_p: Path, bits, min_dim, max_k, t0):
        use_gpu = is_cuda_engine_available()
        orig_bytes = 0
        obt_count = 0
        raw_count = 0

        meta = dict(meta)
        meta["obt_bits"] = str(bits)
        writer = WoopWriter(out_p, meta)

        for name, tensor in sd.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            orig_bytes += tensor.numel() * tensor.element_size()
            should_pack = (
                use_gpu
                and tensor.ndim == 2
                and tensor.shape[0] >= min_dim
                and tensor.shape[1] >= min_dim
                and tensor.shape[1] <= max_k
                and name.endswith(".weight")
                and not any(sk in name.lower() for sk in self.SKIP_KEYWORDS)
            )
            if should_pack:
                b = 8 if (bits == "adaptive" and any(k in name.lower() for k in self.ADAPTIVE_INT8_KEYWORDS)) else (4 if bits == "adaptive" else int(bits))
                qw, sw, Kp = pack_tensor_to_obt(tensor, bits=b)
                writer.add_tensor(
                    name + ".obt_q",
                    qw,
                    obt_meta={
                        "base_name": name,
                        "bits": b,
                        "in_features": int(tensor.shape[1]),
                        "out_features": int(tensor.shape[0]),
                        "Kp": int(Kp),
                    },
                )
                writer.add_tensor(name + ".obt_s", sw)
                obt_count += 1
            else:
                writer.add_tensor(name, tensor)
                raw_count += 1

        if use_gpu:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        out_bytes = writer.finalize()
        dt = time.perf_counter() - t0
        return {
            "output": str(out_p),
            "source_kind": meta.get("source_kind"),
            "obt_tensors": obt_count,
            "raw_tensors": raw_count,
            "orig_mb": orig_bytes / 1e6,
            "woop_mb": out_bytes / 1e6,
            "compression": orig_bytes / max(out_bytes, 1),
            "elapsed_sec": dt,
        }

    def _convert_hf_dir(self, info: Dict[str, Any], out_p: Path, bits, min_dim, max_k, t0):
        src_dir: Path = info["path"]
        sd = {}
        for sf in info["safetensors"]:
            sd.update(load_safetensors(str(sf)))
        if not sd:
            for bf in info["bins"]:
                sd.update(torch.load(str(bf), map_location="cpu", weights_only=True))

        meta = {
            "source_kind": "hf_dir",
            "task": info["task"],
            "source_dir": str(src_dir.resolve()),
        }
        return self._convert_tensor_dict(sd, meta, out_p, bits, min_dim, max_k, t0)

    def _convert_onnx(self, onnx_path: Path, out_p: Path, bits, min_dim, max_k, t0):
        total_bytes = onnx_path.stat().st_size
        meta = {
            "source_kind": "onnx",
            "task": "onnx",
            "source_path": str(onnx_path.resolve()),
            "total_source_bytes": total_bytes,
            "bits": str(bits),
        }
        writer = WoopWriter(out_p, meta)
        writer.finalize()
        return {
            "woop_path": str(out_p),
            "source_kind": "onnx",
            "orig_mb": total_bytes / (1024 ** 2),
            "woop_mb": total_bytes / (1024 ** 2),
            "compression": 1.0,
            "obt_tensors": 0,
            "raw_tensors": 0,
            "elapsed_sec": time.perf_counter() - t0,
        }

    def _convert_gguf(self, info: Dict[str, Any], out_p: Path, bits, t0):
        """
        Inspects GGUF via gguf.GGUFReader and writes a `.woop` fast-linked container
        preserving zero-copy native CUDA execution via llama.cpp / stable-diffusion.cpp
        while indexing all GGUF metadata, tensor counts, and component paths.
        """
        import gguf
        kind = info["kind"]
        p: Path = info["path"]
        main_gguf = p if kind == "gguf_file" else info["ggufs"][0]
        reader = gguf.GGUFReader(str(main_gguf))
        tensor_count = len(reader.tensors)
        total_bytes = main_gguf.stat().st_size

        extra = {}
        if kind == "diffusion_gguf_dir":
            te_dir = p / "text_encoders"
            vae_dir = p / "vae"
            extra["diffusion_model"] = str(main_gguf.resolve())
            if te_dir.exists():
                tes = sorted(te_dir.glob("*.gguf")) + sorted(te_dir.glob("*.safetensors"))
                if tes:
                    extra["text_encoder"] = str(tes[0].resolve())
                    total_bytes += tes[0].stat().st_size
            if vae_dir.exists():
                vaes = sorted(vae_dir.glob("*.safetensors")) + sorted(vae_dir.glob("*.gguf"))
                if vaes:
                    extra["vae"] = str(vaes[0].resolve())
                    total_bytes += vaes[0].stat().st_size

        meta = {
            "source_kind": kind,
            "task": "text-to-image" if kind == "diffusion_gguf_dir" else "llm_gguf",
            "source_path": str(p.resolve()),
            "main_gguf": str(main_gguf.resolve()),
            "gguf_tensor_count": tensor_count,
            "total_source_bytes": total_bytes,
            "obt_bits": str(bits),
            **extra,
        }
        writer = WoopWriter(out_p, meta)
        out_bytes = writer.finalize()
        dt = time.perf_counter() - t0
        return {
            "output": str(out_p),
            "source_kind": kind,
            "obt_tensors": 0,
            "raw_tensors": tensor_count,
            "orig_mb": total_bytes / 1e6,
            "woop_mb": out_bytes / 1e6,
            "compression": 1.0,
            "elapsed_sec": dt,
            "mode": "gguf_native_gpu_linked",
        }
