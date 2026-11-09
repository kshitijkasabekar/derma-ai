"""Config-driven training entrypoint.

Usage:
    python -m skinai.train --config configs/vgg16_baseline.yaml
    python -m skinai.train --config configs/efficientnet_b0.yaml
    python -m skinai.train --config configs/smoke_test.yaml
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from skinai.config import load_config
from skinai.seed import set_seed


def train_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 42)))
    framework = str(cfg.get("framework", "keras")).lower()
    if framework == "keras":
        from skinai.train_keras import train_keras

        return train_keras(cfg)
    if framework in {"torch", "pytorch"}:
        from skinai.train_torch import train_torch

        return train_torch(cfg)
    raise ValueError(f"Unknown framework: {framework}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a SkinAI model from YAML config")
    p.add_argument("--config", required=True, help="Path to configs/*.yaml")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    print(f"Loaded config: {cfg.get('_config_path')}")
    print(f"Experiment: {cfg.get('experiment_name')} | framework={cfg.get('framework')}")
    meta = train_from_config(cfg)
    print("Training finished.")
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
