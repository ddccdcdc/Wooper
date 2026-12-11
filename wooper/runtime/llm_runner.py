"""
Universal LLM & Vision-Language (VLM) Runner for Wooper:
  1. `.woop` (OBT-4 / OBT-8 / Adaptive) loaded via mmap directly into GPU/Pinned-RAM
  2. HuggingFace / Safetensors LLM & VLM (Qwen, PaddleOCR-VL, Llama, Mistral, etc.)
  3. GGUF LLMs via llama-cpp-python with tiered `n_gpu_layers` VRAM/RAM balancing!
"""
import gc
import time
from pathlib import Path
from typing import Dict, Any, Optional
import torch
from PIL import Image

from ..format.woop_io import WoopReader
from ..native.engine import OBTLinear, convert_module_to_obt, is_cuda_engine_available
from ..native.llm_cpp_engine import WooperCppLLMEngine, WooperCpuLLMEngine
from ..hardware import detect_hardware
from ..resources import PlacementPlan


def _apply_woop_weights_to_model(model: torch.nn.Module, reader: WoopReader, vram_budget_bytes: int):
    """
    Fast mmap loader: streams packed OBT tensors from `.woop` directly into GPU VRAM,
    automatically spilling overflow layers into pinned System RAM!
    """
    used_vram = 0
    obt_gpu = 0
    obt_ram = 0

    # Group OBT tensors by base_name (e.g. "model.layers.0.mlp.gate_proj.weight")
    obt_map = {}
    for tname, info in reader.tensors.items():
        if "obt" in info:
            base = info["obt"]["base_name"]
            obt_map[base] = (tname, base + ".obt_s", info["obt"])

    # Replace matching nn.Linear modules with OBTLinear loaded from mmap!
    def _replace(mod, prefix=""):
        nonlocal used_vram, obt_gpu, obt_ram
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            w_key = f"{full}.weight"
            if isinstance(child, torch.nn.Linear) and w_key in obt_map:
                q_key, s_key, om = obt_map[w_key]
                nbytes = reader.tensors[q_key]["nbytes"] + reader.tensors[s_key]["nbytes"]
                offload = (used_vram + nbytes) > vram_budget_bytes
                qw = reader.get_tensor(q_key, pin_memory=offload)
                sw = reader.get_tensor(s_key, pin_memory=offload)
                b_key = f"{full}.bias"
                bias = reader.get_tensor(b_key, pin_memory=offload) if b_key in reader.tensors else None
                obt_mod = OBTLinear.from_packed(
                    in_features=om["in_features"],
                    out_features=om["out_features"],
                    bits=om["bits"],
                    q_weight=qw,
                    s_weight=sw,
                    bias=bias,
                    offload_to_ram=offload,
                )
                setattr(mod, name, obt_mod)
                if offload:
                    obt_ram += 1
                else:
                    obt_gpu += 1
                    used_vram += nbytes
            else:
                _replace(child, full)

    _replace(model)
    torch.cuda.empty_cache()
    return {"obt_gpu": obt_gpu, "obt_ram": obt_ram, "vram_mb": used_vram / 1e6}


class LLMRunner:
    def __init__(self, source_path: str | Path, plan: PlacementPlan, woop_path: Optional[str | Path] = None, bits: str | int = 8):
        self.source_path = Path(source_path)
        self.woop_path = Path(woop_path) if woop_path else None
        self.plan = plan
        self.bits = bits
        self.backend = None
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.task = "llm"
        self.load_stats: Dict[str, Any] = {}

    def load(self):
        t0 = time.perf_counter()
        hw = detect_hardware()
        if self.source_path.suffix.lower() == ".gguf":
            self._load_gguf()
        elif hw.supports_obt_cuda and self.plan.tier == "FULL_GPU" and WooperCppLLMEngine.supports_model_dir(self.source_path):
            b = 4 if str(self.bits) == "4" else 8
            self.backend = "wooper_cpp_cuda_graph"
            self.task = "llm"
            self.model = WooperCppLLMEngine(self.source_path, bits=b, max_seq_len=2048)
            self.load_stats = self.model.load()
        elif hw.accelerator == "cpu" and WooperCpuLLMEngine.supports_model_dir(self.source_path):
            # Pure C++ AVX2 + OpenMP multi-threaded CPU core (ZERO Python in decode loop!)
            self.backend = "wooper_cpp_cpu_avx2"
            self.task = "llm"
            self.model = WooperCpuLLMEngine(self.source_path, max_seq_len=2048)
            self.load_stats = self.model.load()
        else:
            self._load_hf_or_woop()
        self.load_stats["load_sec"] = round(time.perf_counter() - t0, 2)
        return self.load_stats

    def _load_gguf(self):
        from llama_cpp import Llama
        self.backend = "llama_cpp"
        self.task = "llm"
        n_gpu = self.plan.n_gpu_layers
        self.model = Llama(
            model_path=str(self.source_path),
            n_gpu_layers=n_gpu,
            n_ctx=2048,
            use_mmap=True,
            verbose=False,
        )
        self.load_stats = {"backend": "llama_cpp_cuda", "n_gpu_layers": n_gpu}

    def _load_hf_or_woop(self):
        import json
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor

        cfg_path = self.source_path / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        archs = " ".join(cfg.get("architectures", [])).lower()
        mtype = str(cfg.get("model_type", "")).lower()
        is_vlm = ("vl" in archs or "vl" in mtype or "paddleocr" in mtype)

        dtype = torch.float16
        if is_vlm:
            self.task = "vlm"
            try:
                self.processor = AutoProcessor.from_pretrained(str(self.source_path), trust_remote_code=False, local_files_only=True)
                self.model = AutoModelForImageTextToText.from_pretrained(
                    str(self.source_path),
                    dtype=dtype,
                    trust_remote_code=False,
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                ).eval()
            except Exception:
                self.processor = AutoProcessor.from_pretrained(str(self.source_path), trust_remote_code=True, local_files_only=True)
                self.model = AutoModelForImageTextToText.from_pretrained(
                    str(self.source_path),
                    dtype=dtype,
                    trust_remote_code=True,
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                ).eval()
            self.tokenizer = getattr(self.processor, "tokenizer", None)
        else:
            self.task = "llm"
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.source_path), trust_remote_code=True, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.source_path),
                dtype=dtype,
                trust_remote_code=True,
                local_files_only=True,
                low_cpu_mem_usage=True,
            ).eval()

        vram_budget_bytes = int(max(0.5, self.plan.gpu_budget_gb) * (1024 ** 3))

        if self.woop_path is not None and self.woop_path.exists():
            self.backend = "wooper_obt_mmap"
            with WoopReader(self.woop_path) as reader:
                stats = _apply_woop_weights_to_model(self.model, reader, vram_budget_bytes)
            # Move remaining small non-OBT modules (norms, embeddings, lm_head) to GPU
            self.model.to("cuda")
            self.load_stats = {"backend": "wooper_obt_mmap", **stats}
        elif self.bits in (4, 8, "adaptive"):
            self.backend = "wooper_obt_live"
            self.model.to("cuda")
            stats = convert_module_to_obt(self.model, bits=self.bits, vram_budget_bytes=vram_budget_bytes)
            self.load_stats = {"backend": "wooper_obt_live", **stats}
        else:
            self.backend = "pytorch_fp16"
            self.model.to("cuda")
            self.load_stats = {"backend": "pytorch_fp16"}

    def generate(self, prompt: str, image_path: Optional[str] = None, max_new_tokens: int = 128) -> Dict[str, Any]:
        if self.backend in ("wooper_cpp_cuda_graph", "wooper_cpp_cpu_avx2"):
            return self.model.generate(prompt=prompt, max_new_tokens=max_new_tokens)
        t0 = time.perf_counter()
        if self.backend == "llama_cpp":
            out = self.model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_new_tokens,
                temperature=0.2,
            )
            text = out["choices"][0]["message"]["content"]
            toks = out.get("usage", {}).get("completion_tokens", max(1, len(text.split())))
            dt = time.perf_counter() - t0
            return {"text": text, "tokens": toks, "elapsed_sec": dt, "tok_per_sec": toks / max(dt, 1e-6)}

        if self.task == "vlm" and image_path is not None:
            img = Image.open(image_path).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            if getattr(self.processor, "chat_template", None):
                text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                img_tok = getattr(self.processor, "image_token", None) or getattr(self.tokenizer, "image_token", "<|IMAGE_PLACEHOLDER|>")
                text_in = f"User: <|IMAGE_START|>{img_tok}<|IMAGE_END|>{prompt}\nAssistant: "
            inputs = self.processor(text=[text_in], images=[img], return_tensors="pt").to("cuda")
            for k, v in list(inputs.items()):
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    inputs[k] = v.to(dtype=torch.float16)
            in_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            gen_ids = out_ids[0, in_len:]
            text = self.processor.decode(gen_ids, skip_special_tokens=True)
            dt = time.perf_counter() - t0
            toks = int(gen_ids.numel())
            return {"text": text, "tokens": toks, "elapsed_sec": dt, "tok_per_sec": toks / max(dt, 1e-6)}

        # Standard text LLM
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt
        inputs = self.tokenizer(formatted, return_tensors="pt").to("cuda")
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out_ids[0, in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        dt = time.perf_counter() - t0
        toks = int(gen_ids.numel())
        return {"text": text, "tokens": toks, "elapsed_sec": dt, "tok_per_sec": toks / max(dt, 1e-6)}

    def unload(self):
        if self.backend in ("wooper_cpp_cuda_graph", "wooper_cpp_cpu_avx2") and self.model is not None:
            self.model.unload()
        self.model = None
        self.tokenizer = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
