import os
import csv
import pickle
import argparse
import uuid
from functools import lru_cache
import numpy as np
import torch
import cv2

from torchvision import models
from sklearn.neighbors import NearestNeighbors

from ml.preprocessing.image_loader import load_image
from ml.preprocessing.image_preprocessing import preprocess_image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _feature_layers():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    layers = torch.nn.Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
    ).to(DEVICE)
    layers.eval()
    return layers


def _load_memory_bank(category):
    artifact_dir = os.path.join(ROOT, "ml", "artifacts")
    pickle_path = os.path.join(artifact_dir, f"patchcore_{category}.pkl")
    numpy_path = os.path.join(artifact_dir, f"{category}_memory_bank.npy")

    if os.path.isfile(pickle_path):
        with open(pickle_path, "rb") as file:
            memory_bank = pickle.load(file)
    elif os.path.isfile(numpy_path):
        memory_bank = np.load(numpy_path)
    else:
        raise FileNotFoundError(
            f"No PatchCore memory bank found for '{category}'. "
            f"Train it with: python -m ml.anomaly_detection.train_patchcore "
            f"--category {category}"
        )

    memory_bank = np.asarray(memory_bank, dtype=np.float32)
    if memory_bank.ndim != 2 or memory_bank.shape[0] == 0:
        raise ValueError(f"PatchCore memory bank for '{category}' is empty or invalid.")
    return memory_bank


def _load_threshold(category):
    threshold_path = os.path.join(ROOT, "outputs", "reports", "anomaly_thresholds.csv")
    if not os.path.isfile(threshold_path):
        return None

    with open(threshold_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("Category") == category:
                try:
                    return float(row["Threshold"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid anomaly threshold for '{category}' in {threshold_path}."
                    ) from error
    return None


def predict(image_path, category, preprocessed_image=None):
    memory_bank = _load_memory_bank(category)
    image = load_image(image_path)
    original = np.asarray(image.convert("RGB").resize((256, 256)))

    if preprocessed_image is None:
        preprocessed_image = preprocess_image(image)
    if preprocessed_image.shape != (256, 256, 3):
        raise ValueError("Preprocessed image must have shape (256, 256, 3).")

    tensor = torch.from_numpy(preprocessed_image).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(DEVICE)

    feature_layers = _feature_layers()
    with torch.no_grad():
        features = feature_layers(tensor)
        features = features.squeeze(0).permute(1, 2, 0)

    feature_array = features.cpu().numpy()
    height, width, channels = feature_array.shape
    if channels != memory_bank.shape[1]:
        raise ValueError(
            f"PatchCore feature dimension mismatch for '{category}': "
            f"extractor produced {channels}, memory bank contains "
            f"{memory_bank.shape[1]}. Retrain the model with the current "
            "ResNet50 feature extractor."
        )

    feature_array = feature_array.reshape(-1, channels)

    nn_model = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn_model.fit(memory_bank)

    distances, _ = nn_model.kneighbors(feature_array)

    anomaly_map = distances.reshape(height, width)

    anomaly_map = cv2.resize(anomaly_map, (256, 256))

    score = float(np.max(anomaly_map))
    threshold = _load_threshold(category)
    anomaly_regions = []
    if threshold is not None:
        _, threshold_map = cv2.threshold(
            anomaly_map.astype(np.float32),
            threshold,
            255,
            cv2.THRESH_BINARY,
        )
        threshold_map = threshold_map.astype(np.uint8)
        contours, _ = cv2.findContours(
            threshold_map,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        anomaly_regions = [
            {
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height),
            }
            for contour in contours
            for x, y, width, height in [cv2.boundingRect(contour)]
        ]

    normalized = cv2.normalize(
        anomaly_map, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    result = cv2.addWeighted(
        cv2.cvtColor(original, cv2.COLOR_RGB2BGR),
        0.6,
        heatmap,
        0.4,
        0
    )

    output_dir = os.path.join(ROOT, "outputs", "heatmaps", category)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{uuid.uuid4().hex}_anomaly.jpg")
    if not cv2.imwrite(output_path, result):
        raise OSError(f"Could not save anomaly heatmap: {output_path}")

    return {
        "category": category,
        "anomaly_score": score,
        "threshold": threshold,
        "status": (
            "UNTHRESHOLDED" if threshold is None
            else "ANOMALY" if score >= threshold
            else "NORMAL"
        ),
        "heatmap": output_path,
        "anomaly_map": anomaly_map,
        "anomaly_regions": anomaly_regions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--category", required=True)

    args = parser.parse_args()

    predict(args.image, args.category)