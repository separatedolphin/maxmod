"""Unified .mmpack Model Package Format Loader & Validator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_PACK_ROOT = Path("/nvme2/mmpack")


@dataclass
class MmpackInfo:
    pack_dir: Path
    manifest: Dict[str, Any]

    @property
    def model_id(self) -> str:
        return str(self.manifest["model_id"])

    @property
    def arch(self) -> str:
        return str(self.manifest["arch"])

    def resolve(self, key: str) -> Optional[Path]:
        val = self.manifest.get("files", {}).get(key)
        if not val:
            return None
        p = Path(val)
        return p if p.is_absolute() else (self.pack_dir / p)

    @property
    def ple_meta(self) -> Dict[str, Any]:
        ple = dict(self.manifest.get("ple", {}))
        for k in ("part0", "part1"):
            if ple.get(k):
                p = Path(ple[k])
                ple[k] = str(p if p.is_absolute() else (self.pack_dir / p))
        return ple

    def load_es_profiles(self) -> Dict[str, Any]:
        p = self.resolve("es_profiles")
        if p and p.exists():
            return json.loads(p.read_text())
        return {}


def resolve_pack_path(model_ref: str | Path) -> Path:
    """Resolve either an explicit directory path or a short model name under /nvme2/mmpack."""
    p = Path(model_ref)
    if p.exists() and (p / "manifest.json").exists():
        return p.resolve()
    aliases = {
        "qwen4": "qwen4-35b-a3b.mmpack",
        "qwen4-35b": "qwen4-35b-a3b.mmpack",
        "qwen4-35b-a3b": "qwen4-35b-a3b.mmpack",
        "qwen4-55b": "qwen4-35b-a3b.mmpack",
        "qwen3.6": "qwen3.6-35b-a3b.mmpack",
        "qwen36": "qwen3.6-35b-a3b.mmpack",
        "qwen3.6-35b": "qwen3.6-35b-a3b.mmpack",
        "qwen3.6-35b-a3b": "qwen3.6-35b-a3b.mmpack",
    }
    key = str(model_ref).lower().strip()
    if key in aliases:
        cand = DEFAULT_PACK_ROOT / aliases[key]
        if cand.exists():
            return cand.resolve()
    cand2 = DEFAULT_PACK_ROOT / str(model_ref)
    if cand2.exists() and (cand2 / "manifest.json").exists():
        return cand2.resolve()
    cand3 = DEFAULT_PACK_ROOT / f"{model_ref}.mmpack"
    if cand3.exists() and (cand3 / "manifest.json").exists():
        return cand3.resolve()
    raise FileNotFoundError(f"Could not find .mmpack model for '{model_ref}' (checked {p} and {DEFAULT_PACK_ROOT})")


def load_mmpack(model_ref: str | Path) -> MmpackInfo:
    pack_dir = resolve_pack_path(model_ref)
    manifest = json.loads((pack_dir / "manifest.json").read_text())
    return MmpackInfo(pack_dir=pack_dir, manifest=manifest)


def list_mmpacks(root: Path = DEFAULT_PACK_ROOT) -> List[MmpackInfo]:
    out: List[MmpackInfo] = []
    if not root.exists():
        return out
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "manifest.json").exists():
            out.append(load_mmpack(child))
    return out
