"""Load the trained MobileNetV2 model and classify one brain MRI image."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent / "models" / "MobileNetV2_CLEAN.keras"
IMAGE_SIZE = (224, 224)

# Keras flow_from_dataframe sorts the training folder names alphabetically
# (glioma, meningioma, notumor, pituitary), so the model outputs follow this order.
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


@lru_cache(maxsize=1)
def load_model():
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess_image(image_file):
    """Return a (1, 224, 224, 3) float array scaled to 0-1, as in training."""
    image = Image.open(image_file).convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def predict_probabilities(image_file):
    """Return a dict of class name -> probability."""
    probabilities = load_model().predict(preprocess_image(image_file), verbose=0)[0]
    return {name: float(p) for name, p in zip(CLASS_NAMES, probabilities)}


def predict_image(image_file):
    """Return the predicted class name and its confidence in percent."""
    probabilities = predict_probabilities(image_file)
    best = max(probabilities, key=probabilities.get)
    return best, probabilities[best] * 100
