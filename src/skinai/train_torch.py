"""PyTorch + timm training with staged fine-tuning."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from skinai.config import resolve_path
from skinai.constants import CLASS_NAMES, IMAGE_SIZE, MALIGNANT_CLASS
from skinai.data import REPO_ROOT
from skinai.datasets import (
    TorchSplitDataset,
    build_torch_transforms,
    class_weight_tensor,
    load_split_df,
)
from skinai.models.timm_backbone import (
    build_timm_classifier,
    build_torch_optimizer,
    count_all_params,
    freeze_backbone,
    unfreeze_top_blocks,
)
from skinai.tracking import Tracker


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    import torch

    model.train(train)
    total_loss = 0.0
    n = 0
    ys, preds = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(yb)
        n += len(yb)
        pred = logits.argmax(dim=1)
        ys.append(yb.detach().cpu().numpy())
        preds.append(pred.detach().cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return {
        "loss": total_loss / max(n, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _eval_full(model, loader, device):
    import torch
    from sklearn.metrics import recall_score

    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            pred = logits.argmax(dim=1)
            ys.append(yb.numpy())
            preds.append(pred.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    malignant_idx = CLASS_NAMES.index(MALIGNANT_CLASS)
    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        average=None,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "malignant_recall": float(per_class_recall[malignant_idx]),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_torch(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    out_dir = resolve_path(cfg.get("output_dir"), REPO_ROOT / "artifacts" / cfg.get("experiment_name", "run"))
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = resolve_path(cfg.get("splits_dir"), REPO_ROOT / "data" / "splits")
    image_size = cfg.get("image_size", list(IMAGE_SIZE))
    image_size = int(image_size[0] if isinstance(image_size, (list, tuple)) else image_size)
    batch_size = int(cfg.get("batch_size", 32))
    seed = int(cfg.get("seed", 42))
    num_workers = int(cfg.get("num_workers", 2))

    train_df = load_split_df("train", splits_dir)
    val_df = load_split_df("val", splits_dir)

    aug_cfg = cfg.get("augmentation", {}) or {}
    train_ds = TorchSplitDataset(
        train_df,
        transform=build_torch_transforms(image_size=image_size, train=True, aug_cfg=aug_cfg),
    )
    val_ds = TorchSplitDataset(
        val_df,
        transform=build_torch_transforms(image_size=image_size, train=False, aug_cfg=aug_cfg),
    )

    loss_cfg = cfg.get("loss", {}) or {}
    sampler = None
    shuffle = True
    if bool(loss_cfg.get("balanced_sampler", False)):
        labels = np.asarray(train_ds.labels_int)
        counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
        counts[counts == 0] = 1.0
        w_per_class = 1.0 / counts
        sample_w = w_per_class[labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=len(sample_w),
            replacement=True,
        )
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = _device()
    print(f"Device: {device}")
    backbone = str(cfg.get("backbone", "efficientnet_b0"))
    model = build_timm_classifier(
        backbone,
        pretrained=bool(cfg.get("pretrained", True)),
        drop_rate=float(cfg.get("drop_rate", 0.2)),
    ).to(device)

    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    weight = None
    if bool(loss_cfg.get("class_weights", True)) and not bool(loss_cfg.get("balanced_sampler", False)):
        weight = torch.tensor(class_weight_tensor(train_ds.labels_int), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

    staged = cfg.get("staged_finetune", {}) or {}
    staged_enabled = bool(staged.get("enabled", True))
    head_epochs = int(staged.get("head_epochs", 5)) if staged_enabled else 0
    unfreeze_epochs = int(staged.get("unfreeze_epochs", cfg.get("epochs", 25)))
    n_blocks = int(staged.get("unfreeze_blocks", 2))
    backbone_lr_mult = float(staged.get("backbone_lr_mult", 0.1))

    tracker = Tracker(cfg, run_name=cfg.get("experiment_name", "torch_run"))
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "stage": [],
    }

    best_f1 = -1.0
    best_path = out_dir / "best.pt"
    es_patience = int((cfg.get("early_stopping", {}) or {}).get("patience", 10))
    patience_left = es_patience

    def run_stage(stage_name: str, n_epochs: int, *, lr_mult: float) -> None:
        nonlocal best_f1, patience_left
        if n_epochs <= 0:
            return
        opt_cfg = dict(cfg.get("optimizer", {}) or {})
        optimizer = build_torch_optimizer(model, opt_cfg, backbone_lr_mult=lr_mult)
        sched_cfg = cfg.get("lr_schedule", {}) or {}
        scheduler = None
        if str(sched_cfg.get("name", "none")).lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs, eta_min=float(sched_cfg.get("min_lr", 1e-6))
            )

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            tr = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            # validation loss
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_losses.append(float(criterion(model(xb), yb).item()))
            va = _eval_full(model, val_loader, device)
            va_loss = float(np.mean(val_losses)) if val_losses else 0.0
            if scheduler is not None:
                scheduler.step()

            history["train_loss"].append(tr["loss"])
            history["train_accuracy"].append(tr["accuracy"])
            history["train_macro_f1"].append(tr["macro_f1"])
            history["val_loss"].append(va_loss)
            history["val_accuracy"].append(va["accuracy"])
            history["val_macro_f1"].append(va["macro_f1"])
            history["stage"].append(stage_name)

            metrics = {
                "train_loss": tr["loss"],
                "train_accuracy": tr["accuracy"],
                "train_macro_f1": tr["macro_f1"],
                "val_loss": va_loss,
                "val_accuracy": va["accuracy"],
                "val_macro_f1": va["macro_f1"],
                "malignant_recall_val": va["malignant_recall"],
            }
            step = len(history["val_macro_f1"])
            tracker.log_metrics(metrics, step=step)
            dt = time.time() - t0
            print(
                f"[{stage_name}] epoch {epoch}/{n_epochs} "
                f"train_acc={tr['accuracy']:.4f} val_acc={va['accuracy']:.4f} "
                f"val_macro_f1={va['macro_f1']:.4f} malign_rec={va['malignant_recall']:.4f} "
                f"({dt:.1f}s)"
            )

            if va["macro_f1"] > best_f1:
                best_f1 = va["macro_f1"]
                patience_left = es_patience
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "backbone": backbone,
                        "class_names": CLASS_NAMES,
                        "image_size": image_size,
                        "val_macro_f1": best_f1,
                        "cfg": {k: v for k, v in cfg.items() if not str(k).startswith("_")},
                    },
                    best_path,
                )
                print(f"  saved best checkpoint -> {best_path} (val_macro_f1={best_f1:.4f})")
            else:
                patience_left -= 1
                if patience_left <= 0 and bool((cfg.get("early_stopping", {}) or {}).get("enabled", True)):
                    print("Early stopping.")
                    return

    # Stage 1: head only
    if staged_enabled:
        freeze_backbone(model)
        print("Stage 1: train classifier head (backbone frozen)")
        run_stage("head", head_epochs, lr_mult=1.0)
        unfreeze_top_blocks(model, n_blocks=n_blocks)
        print(f"Stage 2: unfreeze top {n_blocks} blocks + head")
        run_stage("unfreeze", unfreeze_epochs, lr_mult=backbone_lr_mult)
    else:
        for p in model.parameters():
            p.requires_grad = True
        run_stage("full", int(cfg.get("epochs", 30)), lr_mult=1.0)

    last_path = out_dir / "last.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "backbone": backbone,
            "class_names": CLASS_NAMES,
            "image_size": image_size,
        },
        last_path,
    )

    history_path = out_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    meta = {
        "framework": "torch",
        "backbone": backbone,
        "param_count": count_all_params(model),
        "best_checkpoint": str(best_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "output_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "best_val_macro_f1": best_f1,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "device": str(device),
        "class_names": CLASS_NAMES,
        "note": "Model selection used validation macro-F1 only. Evaluate test once via compare script.",
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tracker.log_artifact(history_path)
    tracker.log_artifact(out_dir / "run_meta.json")
    if best_path.exists():
        tracker.log_artifact(best_path)
    tracker.close()
    print(f"Saved artifacts to {out_dir}")
    return meta
