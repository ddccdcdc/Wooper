"""
Wooper Universal ONNX C++ Runtime Runner:
Executes *ANY* `.onnx` model (Audio TTS like Kokoro-82M, Whisper, YOLO, SAM,
DepthAnything, TensorFlow/JAX/Keras/Paddle exports) in pure C++ via ONNX Runtime
with automatic CUDA GPU / CPU provider selection based on Wooper's ResourceManager.
"""
import time
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import onnxruntime as ort
from ..resources import PlacementPlan


class UniversalONNXRunner:
    def __init__(self, onnx_path: str | Path, plan: PlacementPlan):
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
        if self.plan.tier == "FULL_GPU":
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

    def unload(self):
        self.session = None
