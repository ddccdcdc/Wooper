"""
Wooper Universal ONNX C++ Runtime Runner:
Executes *ANY* `.onnx` model (Background Removal like U2Net/RMBG/BiRefNet, Audio TTS,
Whisper, YOLO, SAM, DepthAnything, TensorFlow/JAX/Keras/Paddle exports) in pure C++
via ONNX Runtime with automatic CUDA GPU / CPU provider selection.
"""
import io
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import onnxruntime as ort
from PIL import Image
from ..resources import PlacementPlan


def _open_image_any(image_ref: str) -> Image.Image:
    """Loads an image from a local path or an http(s) URL."""
    if image_ref.startswith(("http://", "https://")):
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass
        req = urllib.request.Request(image_ref, headers={"User-Agent": "Wooper/0.3.4"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return Image.open(image_ref).convert("RGB")


class UniversalONNXRunner:
    def __init__(self, onnx_path: str | Path, plan: Optional[PlacementPlan] = None):
        self.onnx_path = Path(onnx_path)
        self.plan = plan
        self.session: Optional[ort.InferenceSession] = None
        self.providers_used = []

    def load(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        avail = ort.get_available_providers()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = []
        if self.plan is not None and self.plan.tier == "FULL_GPU":
            for ep in ("CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
                if ep in avail:
                    providers.append(ep)
                    break
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        self.providers_used = self.session.get_providers()
        return {
            "backend": "onnxruntime_cpp",
            "providers": self.providers_used,
            "inputs": [(i.name, i.shape, i.type) for i in self.session.get_inputs()],
            "outputs": [(o.name, o.shape, o.type) for o in self.session.get_outputs()],
            "load_sec": round(time.perf_counter() - t0, 3),
        }

    def run_tensors(self, feed_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out_names = [o.name for o in self.session.get_outputs()]
        outs = self.session.run(out_names, feed_dict)
        dt = time.perf_counter() - t0
        return {
            "outputs": dict(zip(out_names, outs)),
            "elapsed_ms": round(dt * 1000.0, 2),
            "providers": self.providers_used,
        }

    def generate(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        output_image: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        High-level universal vision runner for ONNX models (e.g. U2Net / RMBG / BiRefNet
        background removal, segmentation, depth estimation).
        Accepts a local image path or an http(s) URL and saves the output PNG.
        """
        if self.session is None:
            self.load()
        if not image_path:
            raise ValueError("ONNX vision model requires --image <path_or_url>.")

        inp = self.session.get_inputs()[0]
        shape = inp.shape
        # Determine expected (H, W) from [N, C, H, W] (fallback 320x320 for dynamic axes)
        h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else 320
        w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else 320

        img = _open_image_any(image_path)
        arr = np.array(img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)

        res = self.run_tensors({inp.name: tensor})
        first_out = next(iter(res["outputs"].values()))

        # Convert [1, 1, H, W] or [1, H, W] mask output to RGBA transparent PNG
        mask_arr = np.squeeze(first_out)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[0]
        m_min, m_max = float(mask_arr.min()), float(mask_arr.max())
        mask_norm = (mask_arr - m_min) / (m_max - m_min + 1e-8)
        mask_img = Image.fromarray((mask_norm * 255.0).clip(0, 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)

        out_img = img.convert("RGBA")
        out_img.putalpha(mask_img)

        out_path = Path(output_image) if output_image else (Path.home() / "Desktop" / "wooper_output.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(out_path)

        return {
            "output_image": str(out_path.resolve()),
            "elapsed_sec": round(res["elapsed_ms"] / 1000.0, 3),
            "elapsed_ms": res["elapsed_ms"],
            "providers": res["providers"],
        }

    def unload(self):
        self.session = None
