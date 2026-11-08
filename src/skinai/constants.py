"""Shared constants for SkinAI."""

from __future__ import annotations

# Alphabetical order matches Keras ImageDataGenerator.flow_from_directory
CLASS_NAMES: list[str] = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Eczema Photos",
    "Nail Fungus and other Nail Disease",
]

MALIGNANT_CLASS = (
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions"
)

IMAGE_SIZE = (224, 224)
NUM_CLASSES = len(CLASS_NAMES)

SHORT_CLASS_NAMES: dict[str, str] = {
    "Acne and Rosacea Photos": "acne_rosacea",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions": "malignant",
    "Eczema Photos": "eczema",
    "Nail Fungus and other Nail Disease": "nail",
}
