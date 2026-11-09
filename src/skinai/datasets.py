"""Split-manifest datasets for Keras and PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight

from skinai.constants import CLASS_NAMES, IMAGE_SIZE
from skinai.data import REPO_ROOT, load_split, resolve_image_path


def class_weights_from_labels(labels: list[int] | np.ndarray) -> dict[int, float]:
    y = np.asarray(labels)
    classes = np.arange(len(CLASS_NAMES))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(i): float(w) for i, w in enumerate(weights)}


def class_weight_tensor(labels: list[int] | np.ndarray) -> list[float]:
    mapping = class_weights_from_labels(labels)
    return [mapping[i] for i in range(len(CLASS_NAMES))]


class KerasSplitSequence(tf.keras.utils.Sequence):
    """Keras Sequence over a split CSV with optional on-the-fly augmentation."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        batch_size: int = 32,
        image_size: tuple[int, int] = IMAGE_SIZE,
        shuffle: bool = False,
        augment: bool = False,
        aug_cfg: dict[str, Any] | None = None,
        seed: int = 42,
        repo_root: Path | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.image_size = image_size
        self.shuffle = shuffle
        self.augment = augment
        self.aug_cfg = aug_cfg or {}
        self.seed = seed
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self.label_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}
        self.indices = np.arange(len(self.df))
        self._rng = np.random.default_rng(seed)
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self._rng.shuffle(self.indices)

    def __getitem__(self, batch_idx: int):
        start = batch_idx * self.batch_size
        end = min(start + self.batch_size, len(self.df))
        batch_ids = self.indices[start:end]
        images = []
        labels = []
        for idx in batch_ids:
            row = self.df.iloc[int(idx)]
            path = resolve_image_path(row["path"], self.repo_root)
            img = Image.open(path).convert("RGB").resize(self.image_size)
            arr = np.asarray(img, dtype=np.float32)
            if self.augment:
                arr = self._augment(arr)
            arr = arr / 255.0
            images.append(arr)
            labels.append(self.label_to_idx[row["label"]])
        x = np.stack(images, axis=0)
        y = tf.keras.utils.to_categorical(labels, num_classes=len(CLASS_NAMES))
        return x, y

    def _augment(self, arr: np.ndarray) -> np.ndarray:
        cfg = self.aug_cfg
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if cfg.get("horizontal_flip", False) and self._rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if cfg.get("vertical_flip", False) and self._rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        rot = float(cfg.get("rotation", 0) or 0)
        if rot > 0:
            angle = float(self._rng.uniform(-rot, rot))
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        # brightness jitter
        br = cfg.get("brightness")
        if br:
            low, high = float(br[0]), float(br[1])
            factor = float(self._rng.uniform(low, high))
            arr2 = np.asarray(img, dtype=np.float32) * factor
            img = Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8))
        # mild zoom via crop+resize
        zoom = float(cfg.get("zoom", 0) or 0)
        if zoom > 0:
            z = float(self._rng.uniform(0, zoom))
            w, h = img.size
            dw, dh = int(w * z / 2), int(h * z / 2)
            if dw > 0 and dh > 0:
                img = img.crop((dw, dh, w - dw, h - dh)).resize(self.image_size)
        return np.asarray(img, dtype=np.float32)

    @property
    def labels_int(self) -> list[int]:
        return [self.label_to_idx[x] for x in self.df["label"].tolist()]


def build_torch_transforms(
    *,
    image_size: int,
    train: bool,
    aug_cfg: dict[str, Any] | None = None,
):
    from torchvision import transforms

    aug_cfg = aug_cfg or {}
    if not train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),  # [0,1]
            ]
        )

    ops: list[Any] = [transforms.Resize((image_size, image_size))]
    if aug_cfg.get("horizontal_flip", True):
        ops.append(transforms.RandomHorizontalFlip())
    if aug_cfg.get("vertical_flip", False):
        ops.append(transforms.RandomVerticalFlip())
    rot = float(aug_cfg.get("rotation", 0) or 0)
    if rot > 0:
        ops.append(transforms.RandomRotation(rot))
    cj = aug_cfg.get("color_jitter")
    if cj:
        ops.append(
            transforms.ColorJitter(
                brightness=cj.get("brightness", 0),
                contrast=cj.get("contrast", 0),
                saturation=cj.get("saturation", 0),
                hue=cj.get("hue", 0),
            )
        )
    if aug_cfg.get("randaugment"):
        n = int(aug_cfg["randaugment"].get("num_ops", 2))
        m = int(aug_cfg["randaugment"].get("magnitude", 7))
        ops.append(transforms.RandAugment(num_ops=n, magnitude=m))
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


class TorchSplitDataset:
    """Simple map-style dataset; imported only when torch is available."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        transform: Callable | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self.label_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        import torch

        row = self.df.iloc[idx]
        path = resolve_image_path(row["path"], self.repo_root)
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.label_to_idx[row["label"]]
        return img, torch.tensor(label, dtype=torch.long)

    @property
    def labels_int(self) -> list[int]:
        return [self.label_to_idx[x] for x in self.df["label"].tolist()]


def load_split_df(split: str, splits_dir: Path | None = None) -> pd.DataFrame:
    return load_split(split, splits_dir=splits_dir)
