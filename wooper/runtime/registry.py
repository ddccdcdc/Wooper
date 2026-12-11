"""Local Wooper model registry (Ollama-style catalog of converted `.woop` models)."""
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional


DEFAULT_REGISTRY_DIR = Path(__file__).resolve().parent.parent.parent / ".wooper_registry"


class ModelRegistry:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else DEFAULT_REGISTRY_DIR
        self.models_dir = self.root / "models"
        self.index_path = self.root / "index.json"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._save_index({})

    def _load_index(self) -> Dict[str, Any]:
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_index(self, data: Dict[str, Any]):
        self.index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def register(self, name: str, entry: Dict[str, Any]):
        idx = self._load_index()
        entry = dict(entry)
        entry["name"] = name
        entry["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        idx[name] = entry
        self._save_index(idx)

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self._load_index().get(name)

    def list_models(self) -> List[Dict[str, Any]]:
        return list(self._load_index().values())

    def remove(self, name: str) -> bool:
        idx = self._load_index()
        if name not in idx:
            return False
        entry = idx.pop(name)
        p = Path(entry.get("woop_path", ""))
        if p.exists() and p.is_file() and self.models_dir in p.parents:
            p.unlink(missing_ok=True)
        self._save_index(idx)
        return True
