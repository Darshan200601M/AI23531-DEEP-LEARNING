"""Shared model location, output order and image preparation."""
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().with_name("plant_disease_cnn7_best.keras")
IMG_SIZE = 224

# Output order follows the training notebook.
LABELS = [
    "Apple - Apple Scab", "Apple - Black Rot", "Apple - Cedar Apple Rust", "Apple - Healthy",
    "Blueberry - Healthy", "Cherry - Powdery Mildew", "Cherry - Healthy",
    "Corn (Maize) - Cercospora Leaf Spot / Gray Leaf Spot", "Corn (Maize) - Common Rust",
    "Corn (Maize) - Northern Leaf Blight", "Corn (Maize) - Healthy",
    "Grape - Black Rot", "Grape - Black Measles (Esca)", "Grape - Leaf Blight (Isariopsis Leaf Spot)", "Grape - Healthy",
    "Orange - Citrus Greening (Huanglongbing)", "Peach - Bacterial Spot", "Peach - Healthy",
    "Bell Pepper - Bacterial Spot", "Bell Pepper - Healthy",
    "Potato - Early Blight", "Potato - Late Blight", "Potato - Healthy",
    "Raspberry - Healthy", "Soybean - Healthy", "Squash - Powdery Mildew",
    "Strawberry - Leaf Scorch", "Strawberry - Healthy",
    "Tomato - Bacterial Spot", "Tomato - Early Blight", "Tomato - Late Blight",
    "Tomato - Leaf Mold", "Tomato - Septoria Leaf Spot", "Tomato - Spider Mites (Two-Spotted Spider Mite)",
    "Tomato - Target Spot", "Tomato - Yellow Leaf Curl Virus", "Tomato - Mosaic Virus", "Tomato - Healthy"
]


def prepare_image(image):
    """Convert a Pillow image to one normalized RGB batch."""
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(image, dtype=np.float32)[None, ...] / 255.0
