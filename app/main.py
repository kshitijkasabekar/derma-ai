"""Single Flask app: /health, /predict, and browser UI.

Educational demo only — not a medical device. Uploaded images are not persisted.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

load_dotenv(REPO_ROOT / ".env")

from skinai.advice import generate_advice  # noqa: E402
from skinai.config import load_config  # noqa: E402
from skinai.inference import ModelName, load_classifier  # noqa: E402
from skinai.predict import predict  # noqa: E402

DISCLAIMER = (
    "Educational use only — not a medical diagnosis or treatment plan. "
    "See a qualified clinician for personal advice. Uploaded images are not stored."
)


def _rgb_to_data_url(rgb: list[list[list[int]]] | np.ndarray | None) -> str | None:
    if rgb is None:
        return None
    arr = np.asarray(rgb, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def create_app(
    *,
    model_name: ModelName | None = None,
    advice_provider: str | None = None,
    load_model_eager: bool = False,
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

    name: ModelName = (model_name or os.getenv("SKINAI_MODEL", "efficientnet_b0"))  # type: ignore[assignment]
    if name not in {"efficientnet_b0", "vgg16"}:
        name = "efficientnet_b0"
    provider = advice_provider or os.getenv("ADVICE_PROVIDER", "gemini")
    top_k = 4
    advice_cfg_path = REPO_ROOT / "configs" / "advice.yaml"
    if advice_cfg_path.is_file():
        cfg = load_config(advice_cfg_path)
        provider = advice_provider or os.getenv("ADVICE_PROVIDER") or cfg.get("provider", provider)
        top_k = int(cfg.get("top_k", top_k))

    state: dict[str, Any] = {
        "model_name": name,
        "provider": provider,
        "top_k": top_k,
        "model": None,
        "model_error": None,
    }

    def get_model() -> Any:
        if state["model"] is not None:
            return state["model"]
        try:
            state["model"] = load_classifier(state["model_name"])
            state["model_error"] = None
        except Exception as exc:  # noqa: BLE001
            state["model_error"] = str(exc)
            raise
        return state["model"]

    if load_model_eager:
        try:
            get_model()
        except Exception:
            pass

    @app.get("/health")
    def health():
        weights_ok = False
        try:
            from skinai.inference import default_weights

            weights_ok = default_weights(state["model_name"]).is_file()
        except Exception:  # noqa: BLE001
            weights_ok = False
        return jsonify(
            {
                "status": "ok",
                "model_name": state["model_name"],
                "weights_present": weights_ok,
                "advice_provider": state["provider"],
                "disclaimer": DISCLAIMER,
            }
        )

    def _run_pipeline(image: Image.Image, *, include_gradcam: bool = True) -> dict[str, Any]:
        model = get_model()
        result = predict(
            image,
            model_name=state["model_name"],
            include_gradcam=include_gradcam,
            model=model,
        )
        advice = generate_advice(
            result.predicted_class,
            abstain=result.abstain,
            ood=result.ood,
            provider=state["provider"],
            top_k=state["top_k"],
        )
        payload = result.to_dict()
        # Prefer a compact Grad-CAM representation for JSON clients
        payload["gradcam_png_base64"] = None
        if result.gradcam_overlay_rgb is not None:
            data_url = _rgb_to_data_url(result.gradcam_overlay_rgb)
            payload["gradcam_png_base64"] = data_url.split(",", 1)[1] if data_url else None
        # Drop huge nested list from JSON by default (still available via UI path)
        payload.pop("gradcam_overlay_rgb", None)
        payload["advice"] = advice.to_dict()
        payload["disclaimer"] = DISCLAIMER
        return payload

    @app.post("/predict")
    def predict_api():
        if "file" not in request.files and "image" not in request.files:
            return jsonify({"error": "missing_file", "message": "Upload multipart field 'file' or 'image'."}), 400
        upload = request.files.get("file") or request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify({"error": "empty_file", "message": "No file selected."}), 400
        try:
            image = Image.open(upload.stream).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": "invalid_image", "message": str(exc)}), 400
        include_gradcam = request.args.get("gradcam", "1") not in {"0", "false", "False"}
        try:
            payload = _run_pipeline(image, include_gradcam=include_gradcam)
        except FileNotFoundError as exc:
            return jsonify({"error": "model_unavailable", "message": str(exc)}), 503
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": "prediction_failed", "message": str(exc)}), 500
        # Do not persist uploads — stream only
        return jsonify(payload)

    @app.route("/", methods=["GET", "POST"])
    def ui():
        if request.method == "GET":
            return render_template(
                "index.html",
                disclaimer=DISCLAIMER,
                model_name=state["model_name"],
                provider=state["provider"],
            )

        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return render_template(
                "index.html",
                disclaimer=DISCLAIMER,
                model_name=state["model_name"],
                provider=state["provider"],
                error="Please choose an image file.",
            )
        try:
            raw = upload.read()  # in-memory only
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            return render_template(
                "index.html",
                disclaimer=DISCLAIMER,
                model_name=state["model_name"],
                provider=state["provider"],
                error=f"Could not read image: {exc}",
            )
        try:
            payload = _run_pipeline(image, include_gradcam=True)
        except FileNotFoundError as exc:
            return render_template(
                "index.html",
                disclaimer=DISCLAIMER,
                model_name=state["model_name"],
                provider=state["provider"],
                error=f"Model weights missing: {exc}",
            )
        except Exception as exc:  # noqa: BLE001
            return render_template(
                "index.html",
                disclaimer=DISCLAIMER,
                model_name=state["model_name"],
                provider=state["provider"],
                error=f"Prediction failed: {exc}",
            )

        gradcam_url = None
        if payload.get("gradcam_png_base64"):
            gradcam_url = f"data:image/png;base64,{payload['gradcam_png_base64']}"
        uploaded_url = f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"

        return render_template(
            "result.html",
            disclaimer=DISCLAIMER,
            model_name=state["model_name"],
            provider=state["provider"],
            result=payload,
            advice=payload.get("advice") or {},
            gradcam_url=gradcam_url,
            uploaded_url=uploaded_url,
        )

    return app


app = create_app()


def main() -> None:
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("FLASK_PORT", "7860")))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
