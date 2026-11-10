"""Flask UI — classifier + RAG-grounded Gemini advice."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import Flask, render_template, request
from keras.models import load_model
from keras.preprocessing import image
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
load_dotenv(REPO_ROOT / ".env")

from skinai.advice import generate_advice  # noqa: E402
from skinai.constants import CLASS_NAMES  # noqa: E402

model_skin_disease = load_model("vgg16_adam.h5")
app = Flask(__name__)


def preprocess_image_skin_disease(file_storage) -> np.ndarray:
    image_stream = io.BytesIO(file_storage.read())
    img = Image.open(image_stream).convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        uploaded_file = request.files.get("file")
        if uploaded_file and uploaded_file.filename:
            img_array = preprocess_image_skin_disease(uploaded_file)
            prediction = model_skin_disease.predict(img_array)
            predicted_class_index = int(np.argmax(prediction))
            skin_disease_prediction = CLASS_NAMES[predicted_class_index]

            advice = generate_advice(
                skin_disease_prediction,
                abstain=False,
                ood=False,
                provider="gemini",
            )
            return render_template(
                "result.html",
                skin_disease_prediction=skin_disease_prediction,
                response=advice.text,
                citations=advice.citations,
                used_fallback=advice.used_fallback,
                fallback_reason=advice.fallback_reason,
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
