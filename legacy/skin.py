"""Streamlit UI — classifier + RAG-grounded Gemini advice."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from keras.models import load_model
from keras.preprocessing import image
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
load_dotenv(REPO_ROOT / ".env")

from skinai.advice import generate_advice  # noqa: E402
from skinai.constants import CLASS_NAMES  # noqa: E402

st.set_page_config(page_title="Skin Disease Classifier and Advisor")
st.title("Skin Disease Classifier and Advisor")
st.caption(
    "Educational demo only — not a medical device. The classifier chooses the class; "
    "advice is retrieved from a small knowledge base and never overrides the prediction."
)

model_skin_disease = load_model("vgg16_adam.h5")


def preprocess_image_skin_disease(uploaded_file) -> np.ndarray:
    img = Image.open(uploaded_file).convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array


uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image.", use_column_width=True)
    st.write("")

    if st.button("Classify and Advise"):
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

        st.subheader("Skin Disease Prediction:")
        st.markdown(
            f"<p style='font-size: 18px'><strong>{skin_disease_prediction}</strong></p>",
            unsafe_allow_html=True,
        )

        st.subheader("Educational suggestions (retrieved sources):")
        st.write(advice.text)
        if advice.citations:
            st.markdown("**Sources**")
            for c in advice.citations:
                st.markdown(
                    f"[{c['n']}] {c['organization']} — [{c['title']}]({c['url']}) "
                    f"(retrieved {c['retrieved_date']})"
                )
        if advice.used_fallback:
            st.info(f"Fallback used: {advice.fallback_reason}")
