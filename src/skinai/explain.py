"""Grad-CAM / Grad-CAM++ explainability for Keras VGG16 and timm backbones.

Usage:
    python -m skinai.explain --gallery
    python -m skinai.explain --image path/to.jpg --model vgg16
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from skinai.constants import CLASS_NAMES, IMAGE_SIZE, SHORT_CLASS_NAMES
from skinai.data import REPO_ROOT, load_split, preprocess_image, resolve_image_path

MethodName = Literal["gradcam", "gradcam++"]


@dataclass
class Explanation:
    overlay_rgb: np.ndarray  # uint8 HxWx3
    heatmap: np.ndarray  # float HxW in [0, 1]
    predicted_index: int
    predicted_label: str
    confidence: float
    method: str
    model_name: str


def _overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0,1] heatmap onto an RGB image (uint8 or float)."""
    if image_rgb.dtype != np.uint8:
        base = np.clip(image_rgb, 0, 1)
        if base.max() <= 1.0:
            base = (base * 255).astype(np.uint8)
        else:
            base = np.clip(base, 0, 255).astype(np.uint8)
    else:
        base = image_rgb

    hm = np.clip(heatmap.astype(np.float32), 0, 1)
    cmap = plt.get_cmap("jet")
    colored = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    blended = (
        (1.0 - alpha) * base.astype(np.float32) + alpha * colored.astype(np.float32)
    ).astype(np.uint8)
    return blended


def _normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    denom = float(cam.max()) if cam.max() > 0 else 1.0
    return (cam / denom).astype(np.float32)


# ---------------------------------------------------------------------------
# Keras / VGG16
# ---------------------------------------------------------------------------


def _find_keras_last_conv(model) -> Any:
    """Prefer VGG block5_conv3; else last Conv2D in the graph."""
    import tensorflow as tf

    # Nested VGG16 inside Sequential
    for layer in model.layers:
        if hasattr(layer, "get_layer"):
            try:
                return layer.get_layer("block5_conv3")
            except ValueError:
                pass
        if "block5_conv3" in layer.name:
            return layer

    convs = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    if not convs:
        # search nested
        for layer in model.layers:
            if hasattr(layer, "layers"):
                nested = [l for l in layer.layers if isinstance(l, tf.keras.layers.Conv2D)]
                if nested:
                    return nested[-1]
        raise ValueError("No Conv2D layer found for Grad-CAM")
    return convs[-1]


def _build_keras_grad_model(model):
    """Rebuild a connected Functional graph that exposes last-conv + logits.

    Needed because Sequential(VGG16, Dense...) disconnects nested tensors for
    `Model(inputs=model.input, outputs=[conv.output, model.output])`.
    Layer weights are shared with the original model.
    """
    import tensorflow as tf

    # Prefer nested VGG16 as first layer
    if not model.layers:
        raise ValueError("Empty Keras model")
    base = model.layers[0]
    if not hasattr(base, "layers"):
        raise ValueError("Expected Sequential with a nested VGG16 base as layer 0")

    last_conv_name = "block5_conv3"
    inp = tf.keras.Input(shape=tuple(model.input_shape[1:]))
    x = inp
    conv_tensor = None
    for layer in base.layers:
        # Skip the nested InputLayer when reusing weights
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x)
        if layer.name == last_conv_name:
            conv_tensor = x
    if conv_tensor is None:
        # Fallback: last Conv2D inside base
        conv_tensor = None
        x = inp
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)
            if isinstance(layer, tf.keras.layers.Conv2D):
                conv_tensor = x
        if conv_tensor is None:
            raise ValueError("Could not find a conv tensor inside the VGG base")

    # Remaining Sequential head (Flatten / Dense / Dropout / Softmax)
    y = x
    for layer in model.layers[1:]:
        y = layer(y)
    return tf.keras.Model(inputs=inp, outputs=[conv_tensor, y])


def gradcam_keras(
    model,
    image_f32: np.ndarray,
    *,
    class_index: int | None = None,
    method: MethodName = "gradcam",
    _grad_model_cache: dict | None = None,
) -> tuple[np.ndarray, int, float]:
    """Return (heatmap HxW, pred_idx, confidence). image_f32 is (H,W,3) in [0,1]."""
    import tensorflow as tf

    cache_key = id(model)
    if _grad_model_cache is not None and cache_key in _grad_model_cache:
        grad_model = _grad_model_cache[cache_key]
    else:
        grad_model = _build_keras_grad_model(model)
        if _grad_model_cache is not None:
            _grad_model_cache[cache_key] = grad_model

    x = np.expand_dims(image_f32.astype("float32"), axis=0)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        preds = tf.reshape(preds, (1, -1))
        if class_index is None:
            class_index = int(tf.argmax(preds[0]).numpy())
        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        raise RuntimeError("Gradients w.r.t. last conv were None — graph still broken")
    conv_out = conv_out[0].numpy()
    grads = grads[0].numpy()
    confidence = float(preds[0, class_index].numpy())

    if method == "gradcam":
        weights = grads.mean(axis=(0, 1))
        cam = np.tensordot(conv_out, weights, axes=([2], [0]))
    else:
        # Grad-CAM++
        grads_ = np.maximum(grads, 0)
        sum_acts = conv_out.sum(axis=(0, 1), keepdims=True) + 1e-8
        alpha_num = grads_ ** 2
        alpha_den = 2 * (grads_ ** 2) + sum_acts * (grads_ ** 3)
        alpha_den = np.where(alpha_den != 0.0, alpha_den, 1e-8)
        alphas = alpha_num / alpha_den
        weights = (alphas * np.maximum(grads, 0)).sum(axis=(0, 1))
        cam = np.tensordot(conv_out, weights, axes=([2], [0]))

    # Upsample to input size
    cam = _normalize_cam(cam)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (image_f32.shape[1], image_f32.shape[0]), resample=Image.Resampling.BILINEAR
    )
    heatmap = np.asarray(cam_img).astype(np.float32) / 255.0
    return heatmap, int(class_index), confidence


# ---------------------------------------------------------------------------
# PyTorch / timm
# ---------------------------------------------------------------------------


def _timm_target_layer(model):
    """Last spatial feature layer before global pooling / classifier."""
    if hasattr(model, "conv_head"):
        return model.conv_head
    if hasattr(model, "blocks"):
        return model.blocks[-1]
    if hasattr(model, "stages"):
        return model.stages[-1]
    # fallback: last module with ndim-ish output via named modules
    raise ValueError("Could not locate target layer for timm Grad-CAM")


def gradcam_torch(
    model,
    image_f32: np.ndarray,
    *,
    class_index: int | None = None,
    method: MethodName = "gradcam",
    device: str | None = None,
) -> tuple[np.ndarray, int, float]:
    import torch
    import torch.nn.functional as F

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # CHW tensor in [0,1]
    t = torch.from_numpy(image_f32.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    t.requires_grad_(True)

    target = _timm_target_layer(model)
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def fwd_hook(_m, _i, o):
        activations["value"] = o

    def bwd_hook(_m, _gi, go):
        gradients["value"] = go[0]

    h1 = target.register_forward_hook(fwd_hook)
    h2 = target.register_full_backward_hook(bwd_hook)
    try:
        logits = model(t)
        probs = torch.softmax(logits, dim=1)
        if class_index is None:
            class_index = int(torch.argmax(probs, dim=1).item())
        score = logits[0, class_index]
        model.zero_grad(set_to_none=True)
        score.backward()

        acts = activations["value"]  # (1,C,H,W)
        grads = gradients["value"]
        confidence = float(probs[0, class_index].item())

        if method == "gradcam":
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * acts).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
        else:
            # Grad-CAM++
            grads_pos = F.relu(grads)
            sum_acts = acts.sum(dim=(2, 3), keepdim=True) + 1e-8
            alpha_num = grads_pos ** 2
            alpha_den = 2 * (grads_pos ** 2) + sum_acts * (grads_pos ** 3)
            alphas = alpha_num / (alpha_den + 1e-8)
            weights = (alphas * grads_pos).sum(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))

        cam = cam.squeeze().detach().cpu().numpy()
        cam = _normalize_cam(cam)
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (image_f32.shape[1], image_f32.shape[0]), resample=Image.Resampling.BILINEAR
        )
        heatmap = np.asarray(cam_img).astype(np.float32) / 255.0
        return heatmap, int(class_index), confidence
    finally:
        h1.remove()
        h2.remove()


def explain_image(
    image: str | Path | np.ndarray | Image.Image,
    *,
    model_name: Literal["vgg16", "efficientnet_b0"] = "efficientnet_b0",
    weights_path: str | Path | None = None,
    method: MethodName = "gradcam",
    class_index: int | None = None,
    model: Any | None = None,
    _grad_model_cache: dict | None = None,
) -> Explanation:
    """Public API: image in → overlay heatmap out."""
    if isinstance(image, np.ndarray):
        if image.dtype == np.uint8:
            image_f32 = image.astype(np.float32) / 255.0
            image_u8 = image
        else:
            image_f32 = image.astype(np.float32)
            image_u8 = (np.clip(image_f32, 0, 1) * 255).astype(np.uint8)
    else:
        if isinstance(image, Image.Image):
            img = image.convert("RGB").resize(IMAGE_SIZE)
            image_u8 = np.asarray(img, dtype=np.uint8)
            image_f32 = image_u8.astype(np.float32) / 255.0
        else:
            path = Path(image)
            image_f32 = preprocess_image(path)
            image_u8 = (image_f32 * 255).astype(np.uint8)

    if model is None:
        model = load_model_for_explain(model_name, weights_path)

    if model_name == "vgg16":
        heatmap, pred_idx, conf = gradcam_keras(
            model,
            image_f32,
            class_index=class_index,
            method=method,
            _grad_model_cache=_grad_model_cache,
        )
    else:
        heatmap, pred_idx, conf = gradcam_torch(
            model, image_f32, class_index=class_index, method=method
        )

    overlay = _overlay_heatmap(image_u8, heatmap)
    return Explanation(
        overlay_rgb=overlay,
        heatmap=heatmap,
        predicted_index=pred_idx,
        predicted_label=CLASS_NAMES[pred_idx],
        confidence=conf,
        method=method,
        model_name=model_name,
    )


def load_model_for_explain(
    model_name: Literal["vgg16", "efficientnet_b0"],
    weights_path: str | Path | None = None,
):
    if model_name == "vgg16":
        from tensorflow.keras.models import load_model

        path = Path(weights_path) if weights_path else REPO_ROOT / "vgg16_adam.h5"
        if not path.is_file():
            path = REPO_ROOT / path
        return load_model(str(path))

    import torch

    from skinai.models.timm_backbone import build_timm_classifier

    path = (
        Path(weights_path)
        if weights_path
        else REPO_ROOT / "artifacts" / "efficientnet_b0" / "best.pt"
    )
    if not path.is_file():
        path = REPO_ROOT / path
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    backbone = payload.get("backbone", "efficientnet_b0")
    model = build_timm_classifier(backbone, pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def predict_batch_keras(model, images: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(images, verbose=0))


def predict_batch_torch(model, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size]
            t = torch.from_numpy(chunk.transpose(0, 3, 1, 2)).float().to(device)
            logits = model(t)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def generate_gallery(
    *,
    model_name: Literal["vgg16", "efficientnet_b0"] = "efficientnet_b0",
    weights_path: str | Path | None = None,
    split: str = "val",
    out_dir: Path | None = None,
    method: MethodName = "gradcam",
    low_conf_threshold: float = 0.55,
    per_bucket: int = 1,
    max_scan: int = 400,
) -> dict[str, Any]:
    """Build Grad-CAM gallery: correct / incorrect / low-confidence per class."""
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "reports" / "gradcam" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_split(split)
    # Cap scan for CPU runtime
    if len(df) > max_scan:
        df = df.sample(n=max_scan, random_state=42).reset_index(drop=True)

    label_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}
    paths = [resolve_image_path(p) for p in df["path"]]
    y_true = np.asarray([label_to_idx[l] for l in df["label"]], dtype=np.int64)
    images = np.stack([preprocess_image(p) for p in paths], axis=0)

    model = load_model_for_explain(model_name, weights_path)
    grad_cache: dict = {}
    if model_name == "vgg16":
        proba = predict_batch_keras(model, images)
    else:
        proba = predict_batch_torch(model, images)
    y_pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)

    # Buckets of indices
    selected: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        short = SHORT_CLASS_NAMES[class_name]
        mask_true = y_true == class_idx
        correct_idx = np.where(mask_true & (y_pred == class_idx))[0]
        incorrect_idx = np.where(mask_true & (y_pred != class_idx))[0]
        low_idx = np.where(mask_true & (conf < low_conf_threshold))[0]

        # Prefer highest-conf correct, lowest-conf incorrect, lowest-conf low
        def take(idxs: np.ndarray, order: str, k: int) -> list[int]:
            if len(idxs) == 0:
                return []
            if order == "high_conf":
                ranked = idxs[np.argsort(-conf[idxs])]
            else:
                ranked = idxs[np.argsort(conf[idxs])]
            return ranked[:k].tolist()

        picks = {
            "correct": take(correct_idx, "high_conf", per_bucket),
            "incorrect": take(incorrect_idx, "low_conf", per_bucket),
            "low_confidence": take(low_idx, "low_conf", per_bucket),
        }
        for bucket, inds in picks.items():
            for i in inds:
                selected.append(
                    {
                        "index": int(i),
                        "bucket": bucket,
                        "true_class": class_name,
                        "true_short": short,
                        "pred_class": CLASS_NAMES[int(y_pred[i])],
                        "pred_short": SHORT_CLASS_NAMES[CLASS_NAMES[int(y_pred[i])]],
                        "confidence": float(conf[i]),
                        "path": str(paths[i]),
                    }
                )

    manifest = []
    for item in selected:
        i = item["index"]
        expl = explain_image(
            images[i],
            model_name=model_name,
            method=method,
            model=model,
            class_index=int(y_pred[i]),
            _grad_model_cache=grad_cache,
        )
        fname = (
            f"{item['true_short']}__{item['bucket']}__"
            f"pred-{item['pred_short']}__conf-{item['confidence']:.2f}.png"
        )
        # Panel: original | overlay
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow((images[i] * 255).astype(np.uint8))
        axes[0].set_title("original")
        axes[0].axis("off")
        axes[1].imshow(expl.overlay_rgb)
        axes[1].set_title(
            f"{method} | pred={item['pred_short']}\nconf={item['confidence']:.2f}"
        )
        axes[1].axis("off")
        fig.suptitle(
            f"{model_name} | true={item['true_short']} | {item['bucket']}",
            fontsize=10,
        )
        out_path = out_dir / fname
        fig.tight_layout()
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

        item_out = dict(item)
        item_out["file"] = str(out_path.relative_to(REPO_ROOT)).replace("\\", "/")
        manifest.append(item_out)
        print("Wrote", out_path.name)

    meta = {
        "model_name": model_name,
        "method": method,
        "split": split,
        "low_conf_threshold": low_conf_threshold,
        "n_scanned": int(len(df)),
        "n_gallery": len(manifest),
        "items": manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SkinAI Grad-CAM")
    p.add_argument("--gallery", action="store_true", help="Generate reports/gradcam gallery")
    p.add_argument("--image", type=str, default=None, help="Single image path")
    p.add_argument(
        "--model",
        choices=["vgg16", "efficientnet_b0", "both"],
        default="both",
    )
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--method", choices=["gradcam", "gradcam++"], default="gradcam")
    p.add_argument("--split", default="val")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--low-conf", type=float, default=0.55)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = (
        ["vgg16", "efficientnet_b0"] if args.model == "both" else [args.model]
    )

    if args.gallery:
        for name in models:
            weights = args.weights
            if weights is None:
                if name == "vgg16":
                    weights = str(REPO_ROOT / "vgg16_adam.h5")
                else:
                    weights = str(
                        REPO_ROOT / "artifacts" / "efficientnet_b0" / "best.pt"
                    )
            if not Path(weights).is_file():
                print(f"Skipping {name}: weights not found at {weights}")
                continue
            print(f"=== Gallery for {name} ===")
            generate_gallery(
                model_name=name,  # type: ignore[arg-type]
                weights_path=weights,
                split=args.split,
                out_dir=Path(args.out) / name if args.out else None,
                method=args.method,  # type: ignore[arg-type]
                low_conf_threshold=args.low_conf,
            )
        return 0

    if args.image:
        name = "efficientnet_b0" if args.model == "both" else args.model
        expl = explain_image(
            args.image,
            model_name=name,  # type: ignore[arg-type]
            weights_path=args.weights,
            method=args.method,  # type: ignore[arg-type]
        )
        out = Path(args.out) if args.out else REPO_ROOT / "reports" / "gradcam" / "single.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(expl.overlay_rgb).save(out)
        print(
            f"pred={expl.predicted_label} conf={expl.confidence:.3f} -> {out}"
        )
        return 0

    print("Pass --gallery or --image")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
