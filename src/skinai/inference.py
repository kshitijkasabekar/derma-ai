"""Shared model loading and logit/prob inference for Keras + Torch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from skinai.constants import IMAGE_SIZE
from skinai.data import REPO_ROOT

ModelName = Literal["vgg16", "efficientnet_b0"]


def default_weights(model_name: ModelName) -> Path:
    if model_name == "vgg16":
        return REPO_ROOT / "vgg16_adam.h5"
    return REPO_ROOT / "artifacts" / "efficientnet_b0" / "best.pt"


def load_classifier(
    model_name: ModelName = "efficientnet_b0",
    weights_path: str | Path | None = None,
) -> Any:
    path = Path(weights_path) if weights_path else default_weights(model_name)
    if not path.is_file():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Weights not found: {path}")

    if model_name == "vgg16":
        from tensorflow.keras.models import load_model

        return load_model(str(path))

    import torch

    from skinai.models.timm_backbone import build_timm_classifier

    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    backbone = payload.get("backbone", "efficientnet_b0")
    model = build_timm_classifier(backbone, pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def predict_logits(
    model: Any,
    images: np.ndarray,
    model_name: ModelName,
    batch_size: int = 32,
) -> np.ndarray:
    """Return raw logits (N, C). For Keras softmax models, uses last Dense pre-activation."""
    if model_name == "vgg16":
        import tensorflow as tf

        # Last layer is Dense(softmax). Build a logits model once and cache on the object.
        if not hasattr(model, "_skinai_logits_model"):
            last = model.layers[-1]
            # Clone graph ending before softmax activation
            # Prefer accessing kernel of last Dense
            if not isinstance(last, tf.keras.layers.Dense):
                raise ValueError("Expected final Dense layer on VGG16 model")
            # Functional path through all layers, last Dense with linear activation
            inp = tf.keras.Input(shape=tuple(model.input_shape[1:]))
            x = inp
            for layer in model.layers[:-1]:
                x = layer(x)
            logits = tf.keras.layers.Dense(
                last.units,
                activation=None,
                use_bias=last.use_bias,
                name="logits_linear",
            )(x)
            logits_model = tf.keras.Model(inp, logits)
            # Copy Dense weights
            logits_model.get_layer("logits_linear").set_weights(last.get_weights())
            model._skinai_logits_model = logits_model
        logits = model._skinai_logits_model.predict(images, batch_size=batch_size, verbose=0)
        return np.asarray(logits, dtype=np.float64)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size]
            t = torch.from_numpy(chunk.transpose(0, 3, 1, 2)).float().to(device)
            outs.append(model(t).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def predict_proba_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    from skinai.calibrate import softmax_logits

    return softmax_logits(logits, temperature)
