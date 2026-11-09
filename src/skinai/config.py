"""YAML config loading for training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from skinai.data import REPO_ROOT


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        alt = REPO_ROOT / path
        if alt.is_file():
            cfg_path = alt
        else:
            raise FileNotFoundError(f"Config not found: {path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {cfg_path}")
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def resolve_path(value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()
