"""timm backbones with a linear classification head."""

from __future__ import annotations

from typing import Any

from skinai.constants import NUM_CLASSES


def build_timm_classifier(
    backbone: str = "efficientnet_b0",
    *,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.2,
):
    import timm
    import torch.nn as nn

    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model


def freeze_backbone(model) -> None:
    """Freeze all params except the classifier head."""
    for name, param in model.named_parameters():
        param.requires_grad = False
    # common head attribute names in timm
    for attr in ("classifier", "head", "fc"):
        head = getattr(model, attr, None)
        if head is None:
            continue
        for param in head.parameters():
            param.requires_grad = True


def unfreeze_top_blocks(model, n_blocks: int = 2) -> None:
    """Unfreeze the last n stage/blocks plus the head (EfficientNet-style)."""
    # Always keep head trainable
    freeze_backbone(model)

    # Prefer feature stages if present (EfficientNet / ConvNeXt in timm)
    if hasattr(model, "blocks"):
        blocks = list(model.blocks)
        for block in blocks[-max(1, n_blocks) :]:
            for param in block.parameters():
                param.requires_grad = True
        return

    if hasattr(model, "stages"):
        stages = list(model.stages)
        for stage in stages[-max(1, n_blocks) :]:
            for param in stage.parameters():
                param.requires_grad = True
        return

    # Fallback: unfreeze last fraction of named parameters
    named = list(model.named_parameters())
    n = max(1, len(named) // 4)
    for _, param in named[-n:]:
        param.requires_grad = True


def count_trainable_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_all_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def build_torch_optimizer(model, cfg: dict[str, Any], *, backbone_lr_mult: float = 1.0):
    import torch

    name = str(cfg.get("name", "adamw")).lower()
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.01))

    head_params = []
    backbone_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ("classifier", "head", "fc")):
            head_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if not param_groups:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]

    if name in {"adamw", "adam"}:
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=lr,
            momentum=float(cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported torch optimizer: {name}")
