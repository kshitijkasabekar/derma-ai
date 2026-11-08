"""Dataset helpers: split manifests and image preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array

from skinai.constants import CLASS_NAMES, IMAGE_SIZE

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_DIR = REPO_ROOT / "data" / "splits"


def load_split(split: str, splits_dir: Path | None = None) -> pd.DataFrame:
    """Load a split CSV (`train` / `val` / `test` / `all`)."""
    splits_dir = Path(splits_dir) if splits_dir else DEFAULT_SPLITS_DIR
    path = splits_dir / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    df = pd.read_csv(path)
    required = {"path", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    unknown = sorted(set(df["label"]) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {unknown}")
    return df


def resolve_image_path(relative_path: str, repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root else REPO_ROOT
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return path


def preprocess_image(path: Path, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load an RGB image, resize, scale to [0, 1], return (H, W, 3) float32."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(image_size)
        arr = img_to_array(img).astype("float32") / 255.0
    return arr


def load_xy(
    df: pd.DataFrame,
    repo_root: Path | None = None,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return X (N,H,W,3), y integer labels, and resolved absolute path strings."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    label_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    images: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[str] = []
    for row in df.itertuples(index=False):
        abs_path = resolve_image_path(row.path, root)
        images.append(preprocess_image(abs_path, image_size=image_size))
        labels.append(label_to_idx[row.label])
        paths.append(str(abs_path))
    x = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    return x, y, paths
