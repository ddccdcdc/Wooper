"""
Thin Python administrative binding for Wooper's Pure C++/CUDA Transformer Core
(`wooper_llm_core.dll`). Python ONLY loads weights once and passes prompt token IDs;
ALL Transformer layers, KV cache, RoPE, GQA attention, SwiGLU, GEMV, lm_head, argmax,
and CUDA Graph execution run 100% in C++/CUDA with ZERO Python per token!
"""
import ctypes
import json
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

from ..hardware import find_cuda_bin_dir

_NATIVE_DIR = Path(__file__).resolve().parent
_LIB_EXT = ".dll" if os.name == "nt" else ".so"
_DLL_PATH = _NATIVE_DIR / f"wooper_llm_core{_LIB_EXT}"
_CUDA_BIN = find_cuda_bin_dir()

if _CUDA_BIN and _CUDA_BIN.is_dir() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(_CUDA_BIN))
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(_NATIVE_DIR))

_core = ctypes.CDLL(str(_DLL_PATH)) if _DLL_PATH.exists() else None

if _core is not None:
    _core.wooper_llm_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _core.wooper_llm_create.restype = ctypes.c_void_p

    _core.wooper_llm_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _core.wooper_llm_set_layer.restype = None

    _core.wooper_llm_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    _core.wooper_llm_generate.restype = ctypes.c_int

    _core.wooper_llm_destroy.argtypes = [ctypes.c_void_p]
    _core.wooper_llm_destroy.restype = None


def is_cpp_llm_core_available() -> bool:
    return _core is not None and torch.cuda.is_available()


def _quant_i8_gpu(w: torch.Tensor):
    wf = w.to(device="cuda", dtype=torch.float32)
    sc = wf.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = (wf / sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return q, sc.contiguous()


def _quant_i4_g128_gpu(w: torch.Tensor):
    """
    Quantizes 2D weight [N, K] (K % 128 == 0) into PRE-SPLIT EVEN/ODD nibble layout:
      low nibbles of bytes 0..3 = weights [0, 1, 2, 3]
      high nibbles of bytes 0..3 = weights [4, 5, 6, 7]
    Enables 2-instruction __dp4a unpacking in wooper_llm_core.cu!
    """
    N, K = w.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128 for fast INT4 group-128 GEMV"
    wf = w.to(device="cuda", dtype=torch.float32).reshape(N, K // 128, 128)
    sc = wf.abs().amax(dim=2).clamp(min=1e-8) / 7.0  # [N, K/128]
    q = (wf / sc.unsqueeze(2)).round().clamp(-7, 7).to(torch.int32) & 0xF
    q = q.reshape(N, K // 8, 8)
    packed = (
        q[:, :, 0]
        | (q[:, :, 4] << 4)
        | (q[:, :, 1] << 8)
        | (q[:, :, 5] << 12)
        | (q[:, :, 2] << 16)
        | (q[:, :, 6] << 20)
        | (q[:, :, 3] << 24)
        | (q[:, :, 7] << 28)
    ).to(torch.int32).contiguous()
    return packed, sc.contiguous()


class WooperCppLLMEngine:
    """
    Pure C++/CUDA Transformer engine supporting Qwen2 / Llama / Mistral / Qwen3 models.
    Runs 100% in C++/CUDA with CUDA Graph capture (ZERO Python in token loop!).
    """
    SUPPORTED_MODEL_TYPES = {"qwen2", "llama", "mistral"}

    @classmethod
    def supports_model_dir(cls, model_dir: Path) -> bool:
        cfg_p = Path(model_dir) / "config.json"
        if not cfg_p.exists():
            return False
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        return (
            cfg.get("model_type") in cls.SUPPORTED_MODEL_TYPES
            and cfg.get("hidden_size", 0) % 128 == 0
            and cfg.get("intermediate_size", 0) % 128 == 0
            and is_cpp_llm_core_available()
        )

    def __init__(self, model_dir: str | Path, bits: int = 8, max_seq_len: int = 2048):
        assert bits in (4, 8)
        self.model_dir = Path(model_dir)
        self.bits = bits
        self.max_seq_len = max_seq_len
        self.handle = None
        self._gpu_tensors: List[torch.Tensor] = []  # keep alive on GPU
        self.tokenizer = None
        self.cfg: Dict[str, Any] = {}
        self.weight_bytes = 0

    def load(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))

        # Load safetensors shards
        sd = {}
        for sf in sorted(self.model_dir.glob("*.safetensors")):
            sd.update(load_safetensors(str(sf)))

        n_layers = int(self.cfg["num_hidden_layers"])
        D = int(self.cfg["hidden_size"])
        I = int(self.cfg["intermediate_size"])
        NH = int(self.cfg["num_attention_heads"])
        NKV = int(self.cfg["num_key_value_heads"])
        HD = D // NH
        V = int(self.cfg["vocab_size"])
        eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        theta = float(self.cfg.get("rope_theta", 1000000.0))

        def keep(t: torch.Tensor) -> torch.Tensor:
            self._gpu_tensors.append(t)
            self.weight_bytes += t.numel() * t.element_size()
            return t

        embed_w = keep(sd["model.embed_tokens.weight"].to(device="cuda", dtype=torch.float16).contiguous())
        final_ln_w = keep(sd["model.norm.weight"].to(device="cuda", dtype=torch.float16).contiguous())
        lm_src = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
        lm_bits = self.bits
        lm_q, lm_s = (_quant_i8_gpu if lm_bits == 8 else _quant_i4_g128_gpu)(lm_src)
        lm_q, lm_s = keep(lm_q), keep(lm_s)
        eos_id = int(self.cfg.get("eos_token_id", self.tokenizer.eos_token_id or 151645))

        self.handle = _core.wooper_llm_create(
            n_layers, D, I, NH, NKV, HD, V, self.max_seq_len, self.bits, lm_bits, eps, theta, eos_id,
            embed_w.data_ptr(), final_ln_w.data_ptr(), lm_q.data_ptr(), lm_s.data_ptr(),
        )

        qfn = _quant_i8_gpu if self.bits == 8 else _quant_i4_g128_gpu
        for l in range(n_layers):
            p = f"model.layers.{l}"
            ln1 = keep(sd[f"{p}.input_layernorm.weight"].to(device="cuda", dtype=torch.float16).contiguous())
            ln2 = keep(sd[f"{p}.post_attention_layernorm.weight"].to(device="cuda", dtype=torch.float16).contiguous())

            # Fuse Q, K, V weights (+ biases if present)
            w_qkv = torch.cat([
                sd[f"{p}.self_attn.q_proj.weight"],
                sd[f"{p}.self_attn.k_proj.weight"],
                sd[f"{p}.self_attn.v_proj.weight"],
            ], dim=0)
            qkv_q, qkv_s = qfn(w_qkv)
            qkv_q, qkv_s = keep(qkv_q), keep(qkv_s)

            if f"{p}.self_attn.q_proj.bias" in sd:
                b_qkv = torch.cat([
                    sd[f"{p}.self_attn.q_proj.bias"],
                    sd[f"{p}.self_attn.k_proj.bias"],
                    sd[f"{p}.self_attn.v_proj.bias"],
                ], dim=0).to(device="cuda", dtype=torch.float16).contiguous()
                b_qkv = keep(b_qkv)
                qkv_b_ptr = b_qkv.data_ptr()
            else:
                qkv_b_ptr = 0

            o_q, o_s = qfn(sd[f"{p}.self_attn.o_proj.weight"])
            o_q, o_s = keep(o_q), keep(o_s)

            # Fuse Gate + Up projections
            w_gu = torch.cat([
                sd[f"{p}.mlp.gate_proj.weight"],
                sd[f"{p}.mlp.up_proj.weight"],
            ], dim=0)
            gu_q, gu_s = qfn(w_gu)
            gu_q, gu_s = keep(gu_q), keep(gu_s)

            down_q, down_s = qfn(sd[f"{p}.mlp.down_proj.weight"])
            down_q, down_s = keep(down_q), keep(down_s)

            _core.wooper_llm_set_layer(
                self.handle, l,
                ln1.data_ptr(), ln2.data_ptr(),
                qkv_q.data_ptr(), qkv_s.data_ptr(), qkv_b_ptr,
                o_q.data_ptr(), o_s.data_ptr(),
                gu_q.data_ptr(), gu_s.data_ptr(),
                down_q.data_ptr(), down_s.data_ptr(),
            )

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "backend": f"wooper_cpp_cuda_graph_int{self.bits}",
            "weight_mb": round(self.weight_bytes / 1e6, 1),
            "load_sec": round(dt, 2),
        }

    def generate(self, prompt: str, max_new_tokens: int = 128) -> Dict[str, Any]:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt
        ids = self.tokenizer.encode(formatted)
        eos_id = int(self.cfg.get("eos_token_id", self.tokenizer.eos_token_id or 151645))

        in_arr = (ctypes.c_int32 * len(ids))(*ids)
        out_arr = (ctypes.c_int32 * max_new_tokens)()
        decode_ms = ctypes.c_double(0.0)

        t0 = time.perf_counter()
        n_gen = _core.wooper_llm_generate(
            self.handle, in_arr, len(ids), max_new_tokens, eos_id, out_arr, ctypes.byref(decode_ms)
        )
        total_sec = time.perf_counter() - t0
        gen_ids = [out_arr[i] for i in range(n_gen)]
        if gen_ids and gen_ids[-1] == eos_id:
            gen_ids = gen_ids[:-1]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        dec_toks = max(1, n_gen - 1)
        dec_sec = max(decode_ms.value / 1000.0, 1e-6)
        return {
            "text": text,
            "tokens": n_gen,
            "elapsed_sec": total_sec,
            "decode_ms": decode_ms.value,
            "tok_per_sec": dec_toks / dec_sec,
            "e2e_tok_per_sec": n_gen / max(total_sec, 1e-6),
        }

    def unload(self):
        if self.handle is not None:
            _core.wooper_llm_destroy(self.handle)
            self.handle = None
        self._gpu_tensors.clear()
        torch.cuda.empty_cache()


# ============================================================================
# Pure C++ AVX2 + OpenMP CPU Core Binding (Zero Python in Decode Loop on CPU!)
# ============================================================================
_CPU_DLL_PATH = _NATIVE_DIR / f"wooper_cpu_core{_LIB_EXT}"
_cpu_core = ctypes.CDLL(str(_CPU_DLL_PATH)) if _CPU_DLL_PATH.exists() else None

if _cpu_core is not None:
    _cpu_core.wooper_cpu_llm_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _cpu_core.wooper_cpu_llm_create.restype = ctypes.c_void_p

    _cpu_core.wooper_cpu_llm_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _cpu_core.wooper_cpu_llm_set_layer.restype = None

    _cpu_core.wooper_cpu_llm_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    _cpu_core.wooper_cpu_llm_generate.restype = ctypes.c_int

    _cpu_core.wooper_cpu_llm_destroy.argtypes = [ctypes.c_void_p]
    _cpu_core.wooper_cpu_llm_destroy.restype = None


def is_cpu_llm_core_available() -> bool:
    return _cpu_core is not None


def _quant_i8_cpu(w: torch.Tensor):
    wf = w.detach().float()
    sc = wf.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = (wf / sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return q, sc.contiguous()


class WooperCpuLLMEngine:
    """Pure C++ AVX2 + OpenMP multi-threaded CPU Transformer core (zero GPU required!)."""
    SUPPORTED_MODEL_TYPES = {"qwen2", "llama", "mistral"}

    @classmethod
    def supports_model_dir(cls, model_dir: Path) -> bool:
        cfg_p = Path(model_dir) / "config.json"
        if not cfg_p.exists() or not is_cpu_llm_core_available():
            return False
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        return cfg.get("model_type") in cls.SUPPORTED_MODEL_TYPES

    def __init__(self, model_dir: str | Path, max_seq_len: int = 2048):
        self.model_dir = Path(model_dir)
        self.max_seq_len = max_seq_len
        self.handle = None
        self._cpu_tensors: List[torch.Tensor] = []
        self.tokenizer = None
        self.cfg: Dict[str, Any] = {}
        self.weight_bytes = 0

    def load(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))

        sd = {}
        for sf in sorted(self.model_dir.glob("*.safetensors")):
            sd.update(load_safetensors(str(sf)))

        n_layers = int(self.cfg["num_hidden_layers"])
        D = int(self.cfg["hidden_size"])
        I = int(self.cfg["intermediate_size"])
        NH = int(self.cfg["num_attention_heads"])
        NKV = int(self.cfg["num_key_value_heads"])
        HD = D // NH
        V = int(self.cfg["vocab_size"])
        eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        theta = float(self.cfg.get("rope_theta", 1000000.0))

        def keep(t: torch.Tensor) -> torch.Tensor:
            t = t.contiguous()
            self._cpu_tensors.append(t)
            self.weight_bytes += t.numel() * t.element_size()
            return t

        embed_w = keep(sd["model.embed_tokens.weight"].float())
        final_ln_w = keep(sd["model.norm.weight"].float())
        lm_src = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
        lm_q, lm_s = _quant_i8_cpu(lm_src)
        lm_q, lm_s = keep(lm_q), keep(lm_s)

        self.handle = _cpu_core.wooper_cpu_llm_create(
            n_layers, D, I, NH, NKV, HD, V, self.max_seq_len, eps, theta,
            embed_w.data_ptr(), final_ln_w.data_ptr(), lm_q.data_ptr(), lm_s.data_ptr(),
        )

        for l in range(n_layers):
            p = f"model.layers.{l}"
            ln1 = keep(sd[f"{p}.input_layernorm.weight"].float())
            ln2 = keep(sd[f"{p}.post_attention_layernorm.weight"].float())
            w_qkv = torch.cat([
                sd[f"{p}.self_attn.q_proj.weight"],
                sd[f"{p}.self_attn.k_proj.weight"],
                sd[f"{p}.self_attn.v_proj.weight"],
            ], dim=0)
            qkv_q, qkv_s = _quant_i8_cpu(w_qkv)
            qkv_q, qkv_s = keep(qkv_q), keep(qkv_s)
            if f"{p}.self_attn.q_proj.bias" in sd:
                b_qkv = keep(torch.cat([
                    sd[f"{p}.self_attn.q_proj.bias"],
                    sd[f"{p}.self_attn.k_proj.bias"],
                    sd[f"{p}.self_attn.v_proj.bias"],
                ], dim=0).float())
                qkv_b_ptr = b_qkv.data_ptr()
            else:
                qkv_b_ptr = 0
            o_q, o_s = _quant_i8_cpu(sd[f"{p}.self_attn.o_proj.weight"])
            o_q, o_s = keep(o_q), keep(o_s)
            w_gu = torch.cat([sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]], dim=0)
            gu_q, gu_s = _quant_i8_cpu(w_gu)
            gu_q, gu_s = keep(gu_q), keep(gu_s)
            down_q, down_s = _quant_i8_cpu(sd[f"{p}.mlp.down_proj.weight"])
            down_q, down_s = keep(down_q), keep(down_s)

            _cpu_core.wooper_cpu_llm_set_layer(
                self.handle, l,
                ln1.data_ptr(), ln2.data_ptr(),
                qkv_q.data_ptr(), qkv_s.data_ptr(), qkv_b_ptr,
                o_q.data_ptr(), o_s.data_ptr(),
                gu_q.data_ptr(), gu_s.data_ptr(),
                down_q.data_ptr(), down_s.data_ptr(),
            )

        return {
            "backend": "wooper_cpp_cpu_avx2_openmp_int8",
            "weight_mb": round(self.weight_bytes / 1e6, 1),
            "load_sec": round(time.perf_counter() - t0, 2),
        }

    def generate(self, prompt: str, max_new_tokens: int = 128) -> Dict[str, Any]:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt
        ids = self.tokenizer.encode(formatted)
        eos_id = int(self.cfg.get("eos_token_id", self.tokenizer.eos_token_id or 151645))
        in_arr = (ctypes.c_int32 * len(ids))(*ids)
        out_arr = (ctypes.c_int32 * max_new_tokens)()
        decode_ms = ctypes.c_double(0.0)

        t0 = time.perf_counter()
        n_gen = _cpu_core.wooper_cpu_llm_generate(
            self.handle, in_arr, len(ids), max_new_tokens, eos_id, out_arr, ctypes.byref(decode_ms)
        )
        total_sec = time.perf_counter() - t0
        gen_ids = [out_arr[i] for i in range(n_gen)]
        if gen_ids and gen_ids[-1] == eos_id:
            gen_ids = gen_ids[:-1]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        dec_toks = max(1, n_gen - 1)
        dec_sec = max(decode_ms.value / 1000.0, 1e-6)
        return {
            "text": text,
            "tokens": n_gen,
            "elapsed_sec": total_sec,
            "decode_ms": decode_ms.value,
            "tok_per_sec": dec_toks / dec_sec,
            "e2e_tok_per_sec": n_gen / max(total_sec, 1e-6),
        }

    def unload(self):
        if self.handle is not None:
            _cpu_core.wooper_cpu_llm_destroy(self.handle)
            self.handle = None
        self._cpu_tensors.clear()
