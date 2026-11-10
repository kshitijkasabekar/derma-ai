"""Shared pytest fixtures. Tests must run without GPU or API keys."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def tmp_policy_dir(tmp_path: Path) -> Path:
    d = tmp_path / "policy"
    d.mkdir()
    (d / "temperature.json").write_text(json.dumps({"temperature": 1.0}), encoding="utf-8")
    (d / "abstain_threshold.json").write_text(json.dumps({"threshold": 0.7}), encoding="utf-8")
    (d / "ood_threshold.json").write_text(
        json.dumps({"method": "energy", "threshold": -0.5}),
        encoding="utf-8",
    )
    return d


@pytest.fixture
def solid_image() -> Image.Image:
    return Image.new("RGB", (224, 224), color=(180, 120, 100))


@pytest.fixture
def tmp_image_path(tmp_path: Path, solid_image: Image.Image) -> Path:
    path = tmp_path / "sample.png"
    solid_image.save(path)
    return path


@pytest.fixture
def ood_image_path(repo_root: Path) -> Path:
    path = repo_root / "data" / "ood_non_skin" / "noise_00.png"
    if not path.is_file():
        pytest.skip("OOD sample image missing")
    return path
