"""Score Emotions_classifier.h5 on the FER-2013 test images.

Download FER-2013 (https://www.kaggle.com/datasets/msambare/fer2013), then run:
    python evaluate.py path/to/fer2013/test

The model has no "disgust" class, so those images are left out.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

EMOTIONS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
BATCH_SIZE = 64


def preprocess(path):
    """Same steps as the app: resize to 224x224, grayscale, scale to 0-1."""
    image = Image.open(path).resize((224, 224)).convert("L")
    return np.array(image, dtype="float32")[..., None] / 255.0


def main(test_dir):
    files = [(path, index) for index, name in enumerate(EMOTIONS)
             for path in sorted((Path(test_dir) / name).glob("*.*"))]
    if not files:
        sys.exit(f"No images found under {test_dir}")

    model = load_model(Path(__file__).with_name("Emotions_classifier.h5"), compile=False)
    predictions = []
    for start in range(0, len(files), BATCH_SIZE):
        batch = np.stack([preprocess(path) for path, _ in files[start:start + BATCH_SIZE]])
        predictions.extend(model.predict_on_batch(batch).argmax(axis=1))

    labels = [index for _, index in files]
    print(classification_report(labels, predictions, target_names=EMOTIONS, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(labels, predictions))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
