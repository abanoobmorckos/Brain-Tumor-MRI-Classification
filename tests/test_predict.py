import io

import numpy as np
import pytest
from PIL import Image

import predict


def make_image(size=(300, 260), mode="L"):
    buffer = io.BytesIO()
    Image.new(mode, size, color=128).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_class_order_matches_training_folders():
    training_folders = sorted(["glioma", "meningioma", "notumor", "pituitary"])
    labels = [name.lower().replace(" ", "") for name in predict.CLASS_NAMES]
    assert labels == training_folders


def test_preprocess_shape_and_scale():
    array = predict.preprocess_image(make_image())
    assert array.shape == (1, 224, 224, 3)
    assert array.dtype == np.float32
    assert 0.0 <= array.min() and array.max() <= 1.0


def test_model_file_exists():
    assert predict.MODEL_PATH.is_file()


def test_model_returns_four_probabilities():
    pytest.importorskip("tensorflow")
    probabilities = predict.predict_probabilities(make_image())
    assert list(probabilities) == predict.CLASS_NAMES
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    name, confidence = predict.predict_image(make_image())
    assert name in predict.CLASS_NAMES
    assert 0 <= confidence <= 100
