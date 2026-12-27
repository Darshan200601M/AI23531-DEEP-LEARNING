"""Offline smoke test for model compatibility, not an accuracy evaluation."""
import numpy as np
from PIL import Image
from tensorflow import keras

from leaf_model import LABELS, MODEL_PATH, prepare_image


def main():
    model = keras.models.load_model(MODEL_PATH, compile=False)
    assert len(set(LABELS)) == len(LABELS) == 38
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, len(LABELS))
    batch = np.concatenate([
        prepare_image(Image.new(mode, (80, 120), "white"))
        for mode in ("RGB", "L", "RGBA")
    ])
    assert batch.shape == (3, 224, 224, 3) and batch.dtype == np.float32
    np.testing.assert_allclose(batch, 1.0)
    scores = model([batch], training=False).numpy()
    assert scores.shape == (3, 38) and np.isfinite(scores).all()
    assert (scores >= 0).all()
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-5)
    print("OK: RGB, grayscale and RGBA inputs produced 38 normalized scores each.")


if __name__ == "__main__":
    main()
