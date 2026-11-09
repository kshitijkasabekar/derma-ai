"""VGG16 frozen-backbone baseline (matches original notebooks)."""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16

from skinai.constants import IMAGE_SIZE, NUM_CLASSES


def build_vgg16_baseline(
    *,
    image_size: tuple[int, int] = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    freeze_backbone: bool = True,
    dense_units: int = 512,
    dropout: float = 0.5,
    pretrained: bool = True,
) -> tf.keras.Model:
    weights = "imagenet" if pretrained else None
    base = VGG16(
        weights=weights,
        include_top=False,
        input_shape=(image_size[0], image_size[1], 3),
    )
    for layer in base.layers:
        layer.trainable = not freeze_backbone

    model = models.Sequential(
        [
            base,
            layers.Flatten(),
            layers.Dense(dense_units, activation="relu"),
            layers.Dense(dense_units, activation="relu"),
            layers.Dense(dense_units, activation="relu"),
            layers.Dropout(dropout),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="vgg16_baseline",
    )
    return model


def keras_param_count(model: tf.keras.Model) -> int:
    return int(model.count_params())


def build_keras_optimizer(cfg: dict[str, Any]) -> tf.keras.optimizers.Optimizer:
    name = str(cfg.get("name", "adam")).lower()
    lr = float(cfg.get("lr", 1e-3))
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    if name == "sgd":
        return tf.keras.optimizers.SGD(
            learning_rate=lr, momentum=float(cfg.get("momentum", 0.0))
        )
    if name == "adagrad":
        return tf.keras.optimizers.Adagrad(learning_rate=lr)
    if name == "adadelta":
        return tf.keras.optimizers.Adadelta(learning_rate=lr)
    if name == "nadam":
        return tf.keras.optimizers.Nadam(learning_rate=lr)
    raise ValueError(f"Unsupported Keras optimizer: {name}")
