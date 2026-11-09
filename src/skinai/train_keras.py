"""Keras / TensorFlow training loop (VGG16 baseline and optimizer variants)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from skinai.config import resolve_path
from skinai.constants import CLASS_NAMES, IMAGE_SIZE
from skinai.data import REPO_ROOT
from skinai.datasets import KerasSplitSequence, class_weights_from_labels, load_split_df
from skinai.models.keras_vgg16 import build_keras_optimizer, build_vgg16_baseline, keras_param_count
from skinai.tracking import Tracker


class MacroF1Callback(tf.keras.callbacks.Callback):
    def __init__(self, val_seq: KerasSplitSequence) -> None:
        super().__init__()
        self.val_seq = val_seq
        self.history: list[float] = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ys, preds = [], []
        for i in range(len(self.val_seq)):
            x, y = self.val_seq[i]
            p = self.model.predict(x, verbose=0)
            ys.append(np.argmax(y, axis=1))
            preds.append(np.argmax(p, axis=1))
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(preds)
        macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        logs["val_macro_f1"] = macro
        self.history.append(macro)
        print(f" — val_macro_f1: {macro:.4f}")


def train_keras(cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir = resolve_path(cfg.get("output_dir"), REPO_ROOT / "artifacts" / cfg.get("experiment_name", "run"))
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = resolve_path(cfg.get("splits_dir"), REPO_ROOT / "data" / "splits")
    image_size = tuple(cfg.get("image_size", list(IMAGE_SIZE)))
    if len(image_size) == 1:
        image_size = (int(image_size[0]), int(image_size[0]))
    batch_size = int(cfg.get("batch_size", 32))
    seed = int(cfg.get("seed", 42))
    epochs = int(cfg.get("epochs", 80))

    train_df = load_split_df("train", splits_dir)
    val_df = load_split_df("val", splits_dir)

    aug_cfg = cfg.get("augmentation", {}) or {}
    train_seq = KerasSplitSequence(
        train_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        augment=True,
        aug_cfg=aug_cfg,
        seed=seed,
    )
    val_seq = KerasSplitSequence(
        val_df,
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )

    backbone = str(cfg.get("backbone", "vgg16")).lower()
    if backbone != "vgg16":
        raise ValueError(f"Keras trainer currently supports backbone=vgg16, got {backbone}")

    model = build_vgg16_baseline(
        image_size=image_size,
        freeze_backbone=bool(cfg.get("freeze_backbone", True)),
        dense_units=int(cfg.get("dense_units", 512)),
        dropout=float(cfg.get("dropout", 0.5)),
        pretrained=bool(cfg.get("pretrained", True)),
    )

    loss_cfg = cfg.get("loss", {}) or {}
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    optimizer = build_keras_optimizer(cfg.get("optimizer", {}) or {})
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    class_weight = None
    if bool(loss_cfg.get("class_weights", False)):
        class_weight = class_weights_from_labels(train_seq.labels_int)

    callbacks: list[tf.keras.callbacks.Callback] = []
    f1_cb = MacroF1Callback(val_seq)
    callbacks.append(f1_cb)

    ckpt_path = out_dir / "best.keras"
    monitor = str(cfg.get("early_stopping", {}).get("monitor", "val_macro_f1"))
    mode = "max" if "f1" in monitor or "accuracy" in monitor else "min"
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1,
        )
    )
    es_cfg = cfg.get("early_stopping", {}) or {}
    if es_cfg.get("enabled", True):
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=int(es_cfg.get("patience", 15)),
                restore_best_weights=True,
                verbose=1,
            )
        )
    sched = cfg.get("lr_schedule", {}) or {}
    if str(sched.get("name", "none")).lower() == "reduce_on_plateau":
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                mode=mode,
                factor=float(sched.get("factor", 0.5)),
                patience=int(sched.get("patience", 5)),
                min_lr=float(sched.get("min_lr", 1e-6)),
                verbose=1,
            )
        )

    tracker = Tracker(cfg, run_name=cfg.get("experiment_name", "keras_run"))
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # Persist final + best
    final_path = out_dir / "last.keras"
    model.save(final_path)
    # Also save H5 for compatibility with legacy apps
    h5_path = out_dir / f"{cfg.get('experiment_name', 'model')}.h5"
    try:
        model.save(h5_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not save .h5 ({exc}); .keras still written")

    history_path = out_dir / "history.json"
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    hist["val_macro_f1"] = f1_cb.history
    history_path.write_text(json.dumps(hist, indent=2), encoding="utf-8")

    meta = {
        "framework": "keras",
        "backbone": backbone,
        "param_count": keras_param_count(model),
        "best_checkpoint": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/")
        if ckpt_path.exists()
        else str(final_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "output_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "class_names": CLASS_NAMES,
        "note": "Select on validation only. Run compare/eval on held-out test once.",
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # log last-epoch metrics
    last_metrics = {k: float(v[-1]) for k, v in hist.items() if v}
    tracker.log_metrics(last_metrics)
    tracker.log_artifact(history_path)
    tracker.log_artifact(out_dir / "run_meta.json")
    if ckpt_path.exists():
        tracker.log_artifact(ckpt_path)
    tracker.close()

    print(f"Saved artifacts to {out_dir}")
    return meta
