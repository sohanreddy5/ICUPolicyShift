"""Reproducibility, seeding, hashing, and I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_json(obj: Any, path: Path) -> Path:
    """Write JSON safely, creating parent directories and converting numpy types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(x: Any) -> Any:
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            v = float(x)
            return None if np.isnan(v) or np.isinf(v) else v
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, Path):
            return str(x)
        raise TypeError(f"Unserializable type: {type(x)}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
    return path


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
