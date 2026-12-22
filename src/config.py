"""Configuration loader with automatic Local / Kaggle path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


def project_root() -> Path:
    """Return repository root directory (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else project_root() / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_data_dir(cfg: Dict[str, Any], data_dir: Optional[str | Path] = None, use_sample: bool = False) -> Path:
    """Resolve processed data directory across local workspace and Kaggle."""
    if data_dir is not None:
        return Path(data_dir).resolve()

    env_dir = os.environ.get("NETFLIX_DATA_DIR")
    if env_dir:
        return Path(env_dir).resolve()

    root = project_root()
    if use_sample:
        return (root / cfg["paths"]["sample_dir"]).resolve()

    local_processed = (root / cfg["paths"]["processed_dir"]).resolve()
    if (local_processed / "metadata.json").exists():
        return local_processed

    # Auto-detect Kaggle input directory containing metadata.json
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for candidate in kaggle_input.rglob("metadata.json"):
            if (candidate.parent / "train_user.npy").exists():
                return candidate.parent.resolve()

    return local_processed


def resolve_output_dir(cfg: Dict[str, Any], output_dir: Optional[str | Path] = None) -> Path:
    """Resolve output directory (uses /kaggle/working/outputs on Kaggle by default)."""
    if output_dir is not None:
        out = Path(output_dir).resolve()
    elif Path("/kaggle/working").exists():
        out = Path("/kaggle/working/outputs")
    else:
        out = (project_root() / cfg["paths"]["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Select CUDA if requested/available, else CPU."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)
