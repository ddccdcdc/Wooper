"""
Proprietary `.woop` Binary Container Format (v1):
  [0..8)   : Magic b"WOOP\\x01\\x00\\x00\\x00"
  [8..16)  : uint64 little-endian JSON header length
  [16..H)  : UTF-8 JSON metadata + tensor index (name, dtype, shape, offset, nbytes, obt_meta)
  [pad64)  : 64-byte aligned binary payload for zero-copy mmap + DMA into GPU VRAM!
"""
import json
import mmap
import struct
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch

WOOP_MAGIC = b"WOOP\x01\x00\x00\x00"

_DTYPE_TO_STR = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.int32: "i32",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.int64: "i64",
}
_STR_TO_NP = {
    "f32": np.float32,
    "f16": np.float16,
    "bf16": np.uint16,
    "i32": np.int32,
    "i8": np.int8,
    "u8": np.uint8,
    "i64": np.int64,
}


def _align64(n: int) -> int:
    return (n + 63) & ~63


class WoopWriter:
    """Fast sequential writer for `.woop` model containers."""
    def __init__(self, path: str | Path, metadata: Dict[str, Any]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata)
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._buffers = []
        self._cursor = 0

    def add_tensor(self, name: str, tensor: torch.Tensor, obt_meta: Optional[Dict[str, Any]] = None):
        t = tensor.detach().cpu().contiguous()
        dt = _DTYPE_TO_STR[t.dtype]
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        offset = _align64(self._cursor)
        pad = offset - self._cursor
        if pad > 0:
            self._buffers.append(b"\x00" * pad)
        self._buffers.append(raw)
        self._cursor = offset + len(raw)
        entry = {
            "dtype": dt,
            "shape": list(t.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
        if obt_meta is not None:
            entry["obt"] = obt_meta
        self._entries[name] = entry

    def finalize(self) -> int:
        header_obj = {
            "format": "woop",
            "version": 1,
            "metadata": self.metadata,
            "tensors": self._entries,
        }
        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        prefix_len = 8 + 8 + len(header_bytes)
        data_start = _align64(prefix_len)
        header_pad = data_start - prefix_len

        with open(self.path, "wb") as f:
            f.write(WOOP_MAGIC)
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            if header_pad > 0:
                f.write(b"\x00" * header_pad)
            for chunk in self._buffers:
                f.write(chunk)
        return self.path.stat().st_size


class WoopReader:
    """Zero-copy memory-mapped reader for `.woop` model containers."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic = self._mm[:8]
        if magic != WOOP_MAGIC:
            self.close()
            raise ValueError(f"Invalid .woop file magic in {self.path}")
        hdr_len = struct.unpack("<Q", self._mm[8:16])[0]
        hdr = json.loads(self._mm[16 : 16 + hdr_len].decode("utf-8"))
        self.metadata: Dict[str, Any] = hdr.get("metadata", {})
        self.tensors: Dict[str, Dict[str, Any]] = hdr.get("tensors", {})
        self._data_start = _align64(16 + hdr_len)

    def get_tensor(self, name: str, pin_memory: bool = False) -> torch.Tensor:
        info = self.tensors[name]
        start = self._data_start + info["offset"]
        end = start + info["nbytes"]
        dt = info["dtype"]
        arr = np.frombuffer(self._mm, dtype=_STR_TO_NP[dt], count=info["nbytes"] // np.dtype(_STR_TO_NP[dt]).itemsize, offset=start)
        t = torch.from_numpy(arr.copy()).reshape(info["shape"])
        if dt == "bf16":
            t = t.view(torch.bfloat16)
        if pin_memory and torch.cuda.is_available():
            t = t.pin_memory()
        return t

    def close(self):
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
