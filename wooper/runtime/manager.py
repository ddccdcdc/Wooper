"""
WooperEngine (Enterprise Multi-Model Runtime Manager):
  - Keeps MULTIPLE models resident in memory simultaneously (VRAM + Pinned RAM)
  - Per-model concurrency locks (concurrent users on different models run in parallel;
    concurrent requests on the same model queue safely without KV-cache corruption)
  - Automatic LRU (Least-Recently-Used) Eviction when max_loaded_models or safe VRAM/RAM
    headroom is reached, while respecting `pinned=True` and active in-flight requests!
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Dict, Any, List, Optional

from ..format.converter import UniversalConverter, detect_model_format
from ..format.woop_io import WoopReader
from ..resources import ResourceManager, PlacementPlan, InsufficientMemoryError
from .registry import ModelRegistry
from .llm_runner import LLMRunner
from .image_runner import ImageGenRunner
from .onnx_runner import UniversalONNXRunner


@dataclass
class LoadedModelSlot:
    name: str
    task: str
    runner: Any
    plan: PlacementPlan
    load_stats: Dict[str, Any]
    pinned: bool = False
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    request_count: int = 0
    in_flight: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class WooperEngine:
    def __init__(self, registry_dir: Optional[Path] = None, max_loaded_models: int = 4):
        self.resources = ResourceManager()
        self.registry = ModelRegistry(registry_dir)
        self.converter = UniversalConverter()
        self.max_loaded_models = max(1, max_loaded_models)
        self._pool_lock = threading.RLock()
        self._pool: "OrderedDict[str, LoadedModelSlot]" = OrderedDict()

    @property
    def _active_runner(self):
        """Backwards-compatible accessor returning the most recently used runner."""
        with self._pool_lock:
            if not self._pool:
                return None
            return next(reversed(self._pool.values())).runner

    def convert_and_register(
        self,
        source: str | Path,
        name: Optional[str] = None,
        bits: str | int = 4,
    ) -> Dict[str, Any]:
        src = Path(source)
        model_name = name or src.stem.lower().replace(" ", "-")
        out_path = self.registry.models_dir / f"{model_name}.woop"
        res = self.converter.convert(src, out_path, bits=bits)
        self.registry.register(
            model_name,
            {
                "source_path": str(src.resolve()),
                "woop_path": str(out_path.resolve()),
                "source_kind": res["source_kind"],
                "bits": str(bits),
                "orig_mb": round(res["orig_mb"], 2),
                "woop_mb": round(res["woop_mb"], 2),
                "compression": round(res["compression"], 2),
                "obt_tensors": res["obt_tensors"],
            },
        )
        res["name"] = model_name
        return res

    def resolve_model(self, model_ref: str) -> Dict[str, Any]:
        entry = self.registry.get(model_ref)
        if entry is not None:
            return entry
        # Allow passing a direct http(s) model URL (e.g. .onnx or .gguf) — auto-downloads & caches!
        if model_ref.startswith(("http://", "https://")):
            import urllib.request
            try:
                import truststore
                truststore.inject_into_ssl()
            except Exception:
                pass
            dl_dir = self.registry.root / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            fname = Path(model_ref.split("?")[0]).name or "model.onnx"
            dest = dl_dir / fname
            if not dest.exists():
                req = urllib.request.Request(model_ref, headers={"User-Agent": "Wooper/0.3.4"})
                with urllib.request.urlopen(req, timeout=120.0) as resp, open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
            model_ref = str(dest)
        p = Path(model_ref)
        if p.exists():
            info = detect_model_format(p)
            kind = info["kind"]
            if kind == "woop":
                with WoopReader(p) as r:
                    return {
                        "name": p.stem,
                        "woop_path": str(p.resolve()),
                        "source_path": r.metadata.get("source_dir") or r.metadata.get("source_path"),
                        "metadata": r.metadata,
                    }
            # Run directly in native format — never auto-convert unless the user explicitly runs `wooper convert`!
            total_b = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            meta: Dict[str, Any] = {
                "source_kind": kind,
                "source_path": str(p.resolve()),
                "total_source_bytes": total_b,
            }
            if kind == "onnx":
                meta["task"] = "onnx"
            elif kind == "diffusion_gguf_dir":
                meta["task"] = "text-to-image"
                main_gguf = info["ggufs"][0]
                meta["main_gguf"] = str(main_gguf.resolve())
                meta["diffusion_model"] = str(main_gguf.resolve())
                te_dir, vae_dir = p / "text_encoders", p / "vae"
                if te_dir.exists():
                    tes = sorted(te_dir.glob("*.gguf")) + sorted(te_dir.glob("*.safetensors"))
                    if tes:
                        meta["text_encoder"] = str(tes[0].resolve())
                if vae_dir.exists():
                    vaes = sorted(vae_dir.glob("*.safetensors")) + sorted(vae_dir.glob("*.gguf"))
                    if vaes:
                        meta["vae"] = str(vaes[0].resolve())
            elif kind in ("gguf_file", "llm_gguf_dir"):
                meta["task"] = "llm"
                main_gguf = p if kind == "gguf_file" else info["ggufs"][0]
                meta["main_gguf"] = str(main_gguf.resolve())
            else:
                meta["task"] = info.get("task", "llm")
                if p.is_dir():
                    meta["source_dir"] = str(p.resolve())
            return {
                "name": p.stem.lower().replace(" ", "-"),
                "woop_path": None,
                "source_path": str(p.resolve()),
                "metadata": meta,
            }
        raise FileNotFoundError(f"Model '{model_ref}' not found in Wooper registry or filesystem.")

    def _get_metadata_and_sizes(self, entry: Dict[str, Any]):
        if entry.get("woop_path"):
            woop_p = Path(entry["woop_path"])
            with WoopReader(woop_p) as r:
                meta = dict(r.metadata)
            fallback_b = woop_p.stat().st_size
        else:
            meta = dict(entry.get("metadata", {}))
            fallback_b = int(meta.get("total_source_bytes", 0))
        task = meta.get("task", "llm")
        if task == "text-to-image":
            total_b = int(meta.get("total_source_bytes", fallback_b))
            diff_p = Path(meta.get("diffusion_model", ""))
            peak_b = diff_p.stat().st_size if diff_p.exists() else total_b
            return meta, task, total_b, peak_b
        if meta.get("source_kind") in ("gguf_file", "llm_gguf_dir"):
            total_b = int(meta.get("total_source_bytes", fallback_b))
            return meta, "llm", total_b, None
        if meta.get("source_kind") in ("onnx", "onnx_dir"):
            total_b = int(meta.get("total_source_bytes", fallback_b))
            return meta, "onnx", total_b, None
        total_b = int(meta.get("total_source_bytes", fallback_b))
        return meta, task, total_b, None

    def _evict_one_lru(self) -> Optional[str]:
        """Evicts the oldest idle, non-pinned model from the pool to free VRAM/RAM."""
        with self._pool_lock:
            for name, slot in list(self._pool.items()):
                if not slot.pinned and slot.in_flight == 0:
                    self._pool.pop(name)
                    if hasattr(slot.runner, "unload"):
                        slot.runner.unload()
                    return name
        return None

    def load_model(self, model_ref: str, bits: Optional[str | int] = None, pinned: bool = False) -> Dict[str, Any]:
        with self._pool_lock:
            if model_ref in self._pool:
                slot = self._pool[model_ref]
                if pinned:
                    slot.pinned = True
                slot.last_used = time.time()
                self._pool.move_to_end(model_ref)
                return {
                    "name": model_ref,
                    "task": slot.task,
                    "status": "already_loaded",
                    "pinned": slot.pinned,
                    "plan": slot.plan.summary,
                    "load_stats": slot.load_stats,
                }

        entry = self.resolve_model(model_ref)
        name = entry["name"]

        with self._pool_lock:
            if name in self._pool:
                slot = self._pool[name]
                if pinned:
                    slot.pinned = True
                slot.last_used = time.time()
                self._pool.move_to_end(name)
                return {
                    "name": name,
                    "task": slot.task,
                    "status": "already_loaded",
                    "pinned": slot.pinned,
                    "plan": slot.plan.summary,
                    "load_stats": slot.load_stats,
                }

            # Enforce max_loaded_models via LRU eviction
            evicted = []
            while len(self._pool) >= self.max_loaded_models:
                ev = self._evict_one_lru()
                if ev is None:
                    raise InsufficientMemoryError(
                        f"Cannot load '{name}': pool limit ({self.max_loaded_models}) reached and all resident models are pinned or active."
                    )
                evicted.append(ev)

            meta, task, total_b, peak_b = self._get_metadata_and_sizes(entry)

            # Plan placement; if memory is tight, evict LRU models until it fits!
            plan = None
            while True:
                try:
                    plan = self.resources.plan_placement(weight_bytes=total_b, task=task, peak_stage_bytes=peak_b)
                    break
                except InsufficientMemoryError:
                    ev = self._evict_one_lru()
                    if ev is None:
                        raise
                    evicted.append(ev)

            if task == "text-to-image":
                runner = ImageGenRunner(meta, plan)
                load_stats = {"backend": "sd_cpp_cuda_staged", "tier": plan.tier}
            elif meta.get("source_kind") in ("onnx", "onnx_dir"):
                onnx_p = meta.get("source_path") or entry["source_path"]
                runner = UniversalONNXRunner(onnx_p, plan)
                load_stats = runner.load()
            else:
                src = meta.get("main_gguf") or meta.get("source_dir") or entry["source_path"]
                woop_p = None if meta.get("source_kind") in ("gguf_file", "llm_gguf_dir") else entry.get("woop_path")
                runner = LLMRunner(source_path=src, plan=plan, woop_path=woop_p, bits=bits or entry.get("bits", 8))
                load_stats = runner.load()

            slot = LoadedModelSlot(
                name=name,
                task=task,
                runner=runner,
                plan=plan,
                load_stats=load_stats,
                pinned=pinned,
            )
            self._pool[name] = slot
            return {
                "name": name,
                "task": task,
                "status": "loaded",
                "pinned": pinned,
                "evicted": evicted,
                "plan": plan.summary,
                "load_stats": load_stats,
            }

    def run(
        self,
        model_ref: str,
        prompt: str,
        image_path: Optional[str] = None,
        output_image: Optional[str] = None,
        max_new_tokens: int = 128,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
    ) -> Dict[str, Any]:
        info = self.load_model(model_ref)
        name = info["name"]
        with self._pool_lock:
            slot = self._pool[name]
            slot.in_flight += 1
            slot.last_used = time.time()
            self._pool.move_to_end(name)

        try:
            # Per-model lock allows DIFFERENT models to run concurrently across users!
            with slot.lock:
                slot.request_count += 1
                if isinstance(slot.runner, ImageGenRunner):
                    out_img = output_image or str(Path.home() / "Desktop" / "wooper_output.png")
                    res = slot.runner.generate(prompt=prompt, output_path=out_img, width=width, height=height, steps=steps)
                elif isinstance(slot.runner, UniversalONNXRunner):
                    out_img = output_image or str(Path.home() / "Desktop" / "wooper_output.png")
                    res = slot.runner.generate(prompt=prompt, image_path=image_path, output_image=out_img)
                else:
                    res = slot.runner.generate(prompt=prompt, image_path=image_path, max_new_tokens=max_new_tokens)
            return {**info, **res}
        finally:
            with self._pool_lock:
                if name in self._pool:
                    self._pool[name].in_flight = max(0, self._pool[name].in_flight - 1)
                    self._pool[name].last_used = time.time()

    def unload_model(self, name: str) -> bool:
        with self._pool_lock:
            slot = self._pool.pop(name, None)
            if slot is None:
                return False
            if hasattr(slot.runner, "unload"):
                slot.runner.unload()
            return True

    def unload_all(self) -> int:
        with self._pool_lock:
            n = len(self._pool)
            for slot in self._pool.values():
                if hasattr(slot.runner, "unload"):
                    slot.runner.unload()
            self._pool.clear()
            return n

    def unload_active(self):
        self.unload_all()

    def list_loaded(self) -> List[Dict[str, Any]]:
        with self._pool_lock:
            return [
                {
                    "name": s.name,
                    "task": s.task,
                    "pinned": s.pinned,
                    "in_flight": s.in_flight,
                    "requests": s.request_count,
                    "plan": s.plan.summary,
                    "backend": s.load_stats.get("backend"),
                }
                for s in self._pool.values()
            ]

    def ps(self) -> Dict[str, Any]:
        snap = self.resources.snapshot()
        loaded = self.list_loaded()
        return {
            "loaded_count": len(loaded),
            "max_loaded_models": self.max_loaded_models,
            "loaded_models": loaded,
            "active_model": loaded[-1]["name"] if loaded else None,
            "gpu": snap.gpu_name,
            "vram_free_gb": round(snap.vram_free_gb, 2),
            "vram_total_gb": round(snap.vram_total_gb, 2),
            "ram_avail_gb": round(snap.ram_avail_gb, 2),
            "ram_total_gb": round(snap.ram_total_gb, 2),
        }
