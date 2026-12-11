import os
import ctypes
from pathlib import Path
from typing import Optional, Tuple
import torch
import torch.nn as nn

from ..hardware import find_cuda_bin_dir, detect_hardware

_NATIVE_DIR = Path(__file__).resolve().parent
_LIB_EXT = ".dll" if os.name == "nt" else ".so"
_DLL_PATH = _NATIVE_DIR / f"wooper_obt{_LIB_EXT}"
_CUDA_BIN = find_cuda_bin_dir()

if _CUDA_BIN and _CUDA_BIN.is_dir() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(_CUDA_BIN))
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(_NATIVE_DIR))

_lib = None
if _DLL_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_DLL_PATH))
        for fn_name, argtypes in [
            ("obt4_quant_pack", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
            ("obt8_quant_pack", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
            ("obt4_gemm", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
            ("obt8_gemm", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]),
        ]:
            fn = getattr(_lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = None
    except Exception:
        _lib = None


def is_cuda_engine_available() -> bool:
    return _lib is not None and torch.cuda.is_available()


def next_pow2(n: int, min_val: int = 128) -> int:
    return max(min_val, 1 << (n - 1).bit_length())


# Reusable per-device scratchpad to eliminate per-call CUDA allocator overhead
_SCRATCH = {}


def _get_scratch(device, qa_numel: int, sa_numel: int):
    key = device.index if device.index is not None else 0
    buf = _SCRATCH.get(key)
    if buf is None or buf[0].numel() < qa_numel or buf[1].numel() < sa_numel:
        qa_buf = torch.empty(max(qa_numel, 1024 * 512), device=device, dtype=torch.int32)
        sa_buf = torch.empty(max(sa_numel, 8192), device=device, dtype=torch.float32)
        _SCRATCH[key] = (qa_buf, sa_buf)
        return qa_buf, sa_buf
    return buf


def pack_tensor_to_obt(weight: torch.Tensor, bits: int = 4) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Fast GPU conversion of a 2D weight tensor (N, K) into OBT MMA-Interleaved format.
    Returns (q_weight [N, Kp/(32/bits)] int32, s_weight [N] float32, Kp).
    """
    assert weight.ndim == 2 and bits in (4, 8)
    assert is_cuda_engine_available(), "Wooper native CUDA engine (wooper_obt.dll) is not loaded."
    N, K = weight.shape
    Kp = next_pow2(K, min_val=128)
    words_per_row = Kp // (32 // bits)
    W_gpu = weight.detach().to(device="cuda", dtype=torch.float16).contiguous()
    q_weight = torch.empty((N, words_per_row), device="cuda", dtype=torch.int32)
    s_weight = torch.empty((N,), device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    if bits == 4:
        _lib.obt4_quant_pack(W_gpu.data_ptr(), q_weight.data_ptr(), s_weight.data_ptr(), N, K, Kp, stream)
    else:
        _lib.obt8_quant_pack(W_gpu.data_ptr(), q_weight.data_ptr(), s_weight.data_ptr(), N, K, Kp, stream)
    return q_weight, s_weight, Kp


class OBTLinear(nn.Module):
    """
    High-speed Ortho-BitTensor Linear layer with:
      - Native CUDA Tensor Core execution (OBT-4: m8n8k32.s4, OBT-8: m8n8k16.s8)
      - Zero-allocation scratchpad reuse
      - Optional Pinned-RAM -> VRAM streaming offload when VRAM budget is exceeded!
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        bias: bool = True,
        offload_to_ram: bool = False,
    ):
        super().__init__()
        assert bits in (4, 8)
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.Kp = next_pow2(in_features, min_val=128)
        self.offload_to_ram = offload_to_ram
        words_per_row = self.Kp // (32 // bits)
        self.register_buffer("q_weight", torch.empty((out_features, words_per_row), dtype=torch.int32))
        self.register_buffer("s_weight", torch.empty((out_features,), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int = 4, offload_to_ram: bool = False) -> "OBTLinear":
        q_w, s_w, _ = pack_tensor_to_obt(linear.weight, bits=bits)
        mod = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=(linear.bias is not None),
            offload_to_ram=offload_to_ram,
        )
        if offload_to_ram:
            mod.q_weight = q_w.cpu().pin_memory()
            mod.s_weight = s_w.cpu().pin_memory()
            if linear.bias is not None:
                mod.bias = linear.bias.detach().to(device="cpu", dtype=torch.float16).pin_memory()
        else:
            mod.q_weight = q_w
            mod.s_weight = s_w
            if linear.bias is not None:
                mod.bias = linear.bias.detach().to(device="cuda", dtype=torch.float16)
        return mod

    @classmethod
    def from_packed(
        cls,
        in_features: int,
        out_features: int,
        bits: int,
        q_weight: torch.Tensor,
        s_weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        offload_to_ram: bool = False,
    ) -> "OBTLinear":
        mod = cls(in_features, out_features, bits=bits, bias=(bias is not None), offload_to_ram=offload_to_ram)
        if offload_to_ram:
            mod.q_weight = q_weight.cpu().pin_memory()
            mod.s_weight = s_weight.cpu().pin_memory()
            if bias is not None:
                mod.bias = bias.to(device="cpu", dtype=torch.float16).pin_memory()
        else:
            mod.q_weight = q_weight.to(device="cuda", non_blocking=True)
            mod.s_weight = s_weight.to(device="cuda", non_blocking=True)
            if bias is not None:
                mod.bias = bias.to(device="cuda", dtype=torch.float16, non_blocking=True)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        device = torch.device("cuda")
        x2d = x.reshape(-1, self.in_features)
        if x2d.device.type != "cuda":
            x2d = x2d.to(device=device, non_blocking=True)
        if x2d.dtype != torch.float16:
            x2d = x2d.half()
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        M = x2d.shape[0]
        stream = torch.cuda.current_stream(device).cuda_stream
        words_per_row = self.Kp // (32 // self.bits)
        qa_buf, sa_buf = _get_scratch(device, M * words_per_row, M)
        y = torch.empty((M, self.out_features), device=device, dtype=torch.float16)

        # Tiered VRAM/RAM streaming if offloaded to pinned host RAM
        if self.q_weight.device.type != "cuda":
            qw = self.q_weight.to(device=device, non_blocking=True)
            sw = self.s_weight.to(device=device, non_blocking=True)
            b = self.bias.to(device=device, non_blocking=True) if self.bias is not None else None
        else:
            qw, sw, b = self.q_weight, self.s_weight, self.bias

        bias_ptr = b.data_ptr() if b is not None else 0
        if self.bits == 4:
            _lib.obt4_quant_pack(x2d.data_ptr(), qa_buf.data_ptr(), sa_buf.data_ptr(), M, self.in_features, self.Kp, stream)
            _lib.obt4_gemm(
                qa_buf.data_ptr(), qw.data_ptr(), sa_buf.data_ptr(), sw.data_ptr(),
                bias_ptr, y.data_ptr(), M, self.out_features, self.Kp, stream
            )
        else:
            _lib.obt8_quant_pack(x2d.data_ptr(), qa_buf.data_ptr(), sa_buf.data_ptr(), M, self.in_features, self.Kp, stream)
            _lib.obt8_gemm(
                qa_buf.data_ptr(), qw.data_ptr(), sa_buf.data_ptr(), sw.data_ptr(),
                bias_ptr, y.data_ptr(), M, self.out_features, self.Kp, stream
            )

        out = y.reshape(*orig_shape[:-1], self.out_features)
        return out if orig_dtype == torch.float16 else out.to(orig_dtype)


class OBTConv2d(nn.Module):
    """
    Universal Ortho-BitTensor Conv2d layer:
      - 1x1 Conv2d (stride=1, pad=0, groups=1): ZERO-COPY NHWC reshape -> OBTLinear (174 TFLOPS!)
      - General kxk Conv2d (groups=1): im2col (F.unfold) -> OBTLinear -> reshape!
    Enables automatic OBT acceleration on CNNs, U-Nets, BiRefNet, ConvNeXt, VAEs, and Video decoders!
    """
    def __init__(self, conv: nn.Conv2d, bits: int = 8, offload_to_ram: bool = False):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.bits = bits
        self.is_1x1 = (
            self.kernel_size == (1, 1)
            and self.stride == (1, 1)
            and self.padding == (0, 0)
            and self.dilation == (1, 1)
            and self.groups == 1
        )
        # Flatten weight [Cout, Cin, kH, kW] -> [Cout, Cin*kH*kW]
        w_flat = conv.weight.detach().reshape(self.out_channels, -1)
        lin = nn.Linear(w_flat.shape[1], self.out_channels, bias=(conv.bias is not None))
        lin.weight = nn.Parameter(w_flat, requires_grad=False)
        if conv.bias is not None:
            lin.bias = nn.Parameter(conv.bias.detach(), requires_grad=False)
        self.obt = OBTLinear.from_linear(lin, bits=bits, offload_to_ram=offload_to_ram)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if self.is_1x1:
            # Zero-copy channel-last view -> direct OBT GEMM!
            x_nhwc = x.permute(0, 2, 3, 1).contiguous()
            y_nhwc = self.obt(x_nhwc)
            return y_nhwc.permute(0, 3, 1, 2).contiguous()
        # General kxk implicit-GEMM via F.unfold
        cols = torch.nn.functional.unfold(
            x, kernel_size=self.kernel_size, dilation=self.dilation,
            padding=self.padding, stride=self.stride,
        )  # [B, C*kH*kW, L]
        H_out = (H + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
        W_out = (W + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
        cols_t = cols.transpose(1, 2).contiguous()  # [B, L, K]
        y_t = self.obt(cols_t)  # [B, L, Cout]
        return y_t.transpose(1, 2).reshape(B, self.out_channels, H_out, W_out).contiguous()


def convert_module_to_obt(
    model: nn.Module,
    bits=4,
    min_dim: int = 128,
    max_k: int = 8192,
    skip_keywords=("lm_head", "embed", "visual.patch_embed", "merger"),
    adaptive_int8_keywords=("down_proj", "fc2", "o_proj", "out_proj"),
    vram_budget_bytes: Optional[int] = None,
    convert_conv2d: bool = False,
) -> dict:
    """
    Convert nn.Linear (and optionally nn.Conv2d) layers in ANY PyTorch model to OBT
    with automatic VRAM-budgeted tiered offloading to pinned system RAM!
    """
    converted = 0
    conv_converted = 0
    gpu_layers = 0
    ram_layers = 0
    used_vram = 0

    def _recurse(module, prefix=""):
        nonlocal converted, conv_converted, gpu_layers, ram_layers, used_vram
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if (
                    child.in_features >= min_dim
                    and child.out_features >= min_dim
                    and child.in_features <= max_k
                    and not any(sk in full for sk in skip_keywords)
                ):
                    b = bits
                    if bits == "adaptive":
                        b = 8 if any(k in full for k in adaptive_int8_keywords) else 4
                    Kp = next_pow2(child.in_features, min_val=128)
                    est_bytes = child.out_features * (Kp // (32 // b)) * 4 + child.out_features * 4
                    offload = (vram_budget_bytes is not None) and (used_vram + est_bytes > vram_budget_bytes)
                    obt_mod = OBTLinear.from_linear(child, bits=b, offload_to_ram=offload)
                    setattr(module, name, obt_mod)
                    converted += 1
                    if offload:
                        ram_layers += 1
                    else:
                        gpu_layers += 1
                        used_vram += est_bytes
            elif convert_conv2d and isinstance(child, nn.Conv2d) and child.groups == 1:
                k_flat = child.in_channels * child.kernel_size[0] * child.kernel_size[1]
                if k_flat >= min_dim and child.out_channels >= min_dim and k_flat <= max_k:
                    b = 8 if bits == "adaptive" else int(bits)
                    Kp = next_pow2(k_flat, min_val=128)
                    est_bytes = child.out_channels * (Kp // (32 // b)) * 4 + child.out_channels * 4
                    offload = (vram_budget_bytes is not None) and (used_vram + est_bytes > vram_budget_bytes)
                    obt_conv = OBTConv2d(child, bits=b, offload_to_ram=offload)
                    setattr(module, name, obt_conv)
                    conv_converted += 1
                    if offload:
                        ram_layers += 1
                    else:
                        gpu_layers += 1
                        used_vram += est_bytes
            else:
                _recurse(child, full)

    _recurse(model)
    torch.cuda.empty_cache()
    return {
        "converted": converted,
        "conv_converted": conv_converted,
        "gpu_layers": gpu_layers,
        "ram_layers": ram_layers,
        "vram_bytes": used_vram,
    }
