from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from skinai.constants import CLASS_NAMES, NUM_CLASSES
from skinai.predict import PredictResult, predict


class _DummyModel:
    pass


def _patch_inference(monkeypatch: pytest.MonkeyPatch, logits: np.ndarray) -> None:
    def fake_load(*_a: Any, **_k: Any) -> _DummyModel:
        return _DummyModel()

    def fake_logits(model: Any, images: np.ndarray, model_name: str, batch_size: int = 32) -> np.ndarray:
        assert images.ndim == 4
        n = images.shape[0]
        out = np.repeat(logits.reshape(1, -1), n, axis=0)
        return out.astype(np.float64)

    def fake_explain(*_a: Any, **_k: Any) -> Any:
        class E:
            overlay_rgb = np.zeros((224, 224, 3), dtype=np.uint8)

        return E()

    monkeypatch.setattr("skinai.predict.load_classifier", fake_load)
    monkeypatch.setattr("skinai.predict.predict_logits", fake_logits)
    monkeypatch.setattr("skinai.predict.explain_image", fake_explain)


def test_predict_schema_accept(monkeypatch, solid_image, tmp_policy_dir):
    # Strong peak on class 0 → high confidence, low energy (in-distribution-ish)
    logits = np.array([8.0, 0.1, 0.1, 0.1], dtype=np.float64)
    _patch_inference(monkeypatch, logits)
    result = predict(
        solid_image,
        model_name="efficientnet_b0",
        policy_dir=tmp_policy_dir,
        include_gradcam=True,
    )
    assert isinstance(result, PredictResult)
    data = result.to_dict()
    required = {
        "predicted_class",
        "predicted_index",
        "calibrated_probabilities",
        "confidence",
        "abstain",
        "ood",
        "message",
        "temperature",
        "energy",
        "abstain_threshold",
        "ood_energy_threshold",
        "gradcam_overlay_rgb",
        "model_name",
    }
    assert required <= set(data.keys())
    assert result.ood is False
    assert result.abstain is False
    assert result.predicted_class == CLASS_NAMES[0]
    assert len(result.calibrated_probabilities) == NUM_CLASSES
    assert abs(sum(result.calibrated_probabilities.values()) - 1.0) < 1e-5
    assert result.gradcam_overlay_rgb is not None


def test_predict_abstain_on_low_confidence(monkeypatch, solid_image, tmp_policy_dir):
    # Near-uniform logits → confidence below 0.7 abstain threshold
    logits = np.array([0.2, 0.15, 0.1, 0.05], dtype=np.float64)
    _patch_inference(monkeypatch, logits)
    result = predict(
        solid_image,
        model_name="efficientnet_b0",
        policy_dir=tmp_policy_dir,
        include_gradcam=False,
    )
    assert result.ood is False
    assert result.abstain is True
    assert result.predicted_class is not None
    assert result.confidence < result.abstain_threshold


def test_predict_ood_rejection(monkeypatch, solid_image, tmp_policy_dir):
    # Very negative logits → high energy (> -0.5 threshold) → OOD
    logits = np.array([-5.0, -5.1, -4.9, -5.2], dtype=np.float64)
    _patch_inference(monkeypatch, logits)
    result = predict(
        solid_image,
        model_name="efficientnet_b0",
        policy_dir=tmp_policy_dir,
        include_gradcam=True,
    )
    assert result.ood is True
    assert result.predicted_class is None
    assert result.gradcam_overlay_rgb is None
    assert "out-of-distribution" in result.message.lower() or "out of distribution" in result.message.lower()
