"""Unified prediction API: calibrate + abstain + OOD + Grad-CAM."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from skinai.calibrate import load_temperature, softmax_logits
from skinai.constants import CLASS_NAMES, IMAGE_SIZE
from skinai.data import REPO_ROOT, preprocess_image
from skinai.explain import explain_image
from skinai.inference import ModelName, load_classifier, predict_logits
from skinai.ood import energy_score, load_ood_config

DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "uncertainty"


@dataclass
class PredictResult:
    predicted_class: str | None
    predicted_index: int | None
    calibrated_probabilities: dict[str, float]
    confidence: float
    abstain: bool
    ood: bool
    message: str
    temperature: float
    energy: float
    abstain_threshold: float
    ood_energy_threshold: float
    gradcam_overlay_rgb: list[list[list[int]]] | None  # serializable HxWx3
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_policy(policy_dir: Path) -> dict[str, Any]:
    temp_path = policy_dir / "temperature.json"
    abstain_path = policy_dir / "abstain_threshold.json"
    ood_path = policy_dir / "ood_threshold.json"
    if not temp_path.is_file():
        raise FileNotFoundError(
            f"Missing {temp_path}. Run: python -m skinai.uncertainty --fit"
        )
    temperature = float(json.loads(temp_path.read_text(encoding="utf-8"))["temperature"])
    abstain = json.loads(abstain_path.read_text(encoding="utf-8")) if abstain_path.is_file() else {
        "threshold": 0.0
    }
    ood = load_ood_config(ood_path) if ood_path.is_file() else {"threshold": float("inf")}
    return {
        "temperature": temperature,
        "abstain_threshold": float(abstain["threshold"]),
        "ood_energy_threshold": float(ood["threshold"]),
    }


def _to_image_array(image: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        if arr.shape[:2] != IMAGE_SIZE:
            img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize(IMAGE_SIZE)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr
    if isinstance(image, Image.Image):
        img = image.convert("RGB").resize(IMAGE_SIZE)
        return np.asarray(img, dtype=np.float32) / 255.0
    return preprocess_image(Path(image))


def predict(
    image: str | Path | np.ndarray | Image.Image,
    *,
    model_name: ModelName = "efficientnet_b0",
    weights_path: str | Path | None = None,
    policy_dir: str | Path | None = None,
    include_gradcam: bool = True,
    model: Any | None = None,
) -> PredictResult:
    """Run OOD → classify → calibrate → abstain → optional Grad-CAM.

    If `ood` is True, classification is still computed for diagnostics, but
    `predicted_class` is None and the message tells the caller to reject the image
    (and not call the LLM). If `abstain` is True, same: no LLM / uncertain message.
    """
    policy_dir = Path(policy_dir) if policy_dir else DEFAULT_ARTIFACT_DIR / model_name
    policy = _load_policy(policy_dir)
    temperature = policy["temperature"]
    abstain_thr = policy["abstain_threshold"]
    ood_thr = policy["ood_energy_threshold"]

    if model is None:
        model = load_classifier(model_name, weights_path)

    image_f32 = _to_image_array(image)
    batch = np.expand_dims(image_f32, axis=0)
    logits = predict_logits(model, batch, model_name)
    probs = softmax_logits(logits, temperature)[0]
    energy = float(energy_score(logits, temperature=1.0)[0])
    pred_idx = int(probs.argmax())
    confidence = float(probs.max())
    calibrated = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    ood_flag = bool(energy > ood_thr)
    abstain_flag = (not ood_flag) and bool(confidence < abstain_thr)

    overlay_list = None
    if include_gradcam and not ood_flag:
        expl = explain_image(
            image_f32,
            model_name=model_name,
            model=model,
            class_index=pred_idx,
            method="gradcam",
        )
        overlay_list = expl.overlay_rgb.tolist()

    if ood_flag:
        message = (
            "This image does not look like a skin-lesion photo (out-of-distribution). "
            "No class prediction is returned. Please upload a clear photo of the affected skin "
            "or see a clinician."
        )
        return PredictResult(
            predicted_class=None,
            predicted_index=None,
            calibrated_probabilities=calibrated,
            confidence=confidence,
            abstain=False,
            ood=True,
            message=message,
            temperature=temperature,
            energy=energy,
            abstain_threshold=abstain_thr,
            ood_energy_threshold=ood_thr,
            gradcam_overlay_rgb=None,
            model_name=model_name,
        )

    if abstain_flag:
        message = (
            "The model is uncertain about this image. This is not a diagnosis. "
            "Please see a qualified clinician. No automated advice will be generated."
        )
        return PredictResult(
            predicted_class=CLASS_NAMES[pred_idx],
            predicted_index=pred_idx,
            calibrated_probabilities=calibrated,
            confidence=confidence,
            abstain=True,
            ood=False,
            message=message,
            temperature=temperature,
            energy=energy,
            abstain_threshold=abstain_thr,
            ood_energy_threshold=ood_thr,
            gradcam_overlay_rgb=overlay_list,
            model_name=model_name,
        )

    message = (
        f"Predicted class: {CLASS_NAMES[pred_idx]} "
        f"(calibrated confidence {confidence:.2f}). "
        "Educational use only — not a medical diagnosis."
    )
    return PredictResult(
        predicted_class=CLASS_NAMES[pred_idx],
        predicted_index=pred_idx,
        calibrated_probabilities=calibrated,
        confidence=confidence,
        abstain=False,
        ood=False,
        message=message,
        temperature=temperature,
        energy=energy,
        abstain_threshold=abstain_thr,
        ood_energy_threshold=ood_thr,
        gradcam_overlay_rgb=overlay_list,
        model_name=model_name,
    )
