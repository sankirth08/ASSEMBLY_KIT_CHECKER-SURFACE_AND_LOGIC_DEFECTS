import os
import sys
import argparse
import pickle
import numpy as np
import torch

from torchvision import models, transforms
from sklearn.neighbors import NearestNeighbors

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from ml.preprocessing.image_loader import load_images_from_folder
from ml.preprocessing.image_loader import load_image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

feature_layers = torch.nn.Sequential(
    model.conv1,
    model.bn1,
    model.relu,
    model.maxpool,
    model.layer1,
    model.layer2,
    model.layer3
).to(DEVICE)

feature_layers.eval()


def extract_features(image_path):
    image = load_image(image_path)
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = feature_layers(tensor)

        features = features.squeeze(0)
        features = features.permute(1, 2, 0)

    return features.cpu().numpy().reshape(-1, features.shape[-1])


def train(category):
    train_path = os.path.join(
        ROOT, "data", "raw", "mvtec_loco",
        category, "train", "good"
    )

    if not os.path.isdir(train_path):
        raise FileNotFoundError(f"Training folder not found: {train_path}")

    image_paths = load_images_from_folder(train_path)

    if not image_paths:
        raise ValueError("No training images found.")

    memory_bank = []

    for image_path in image_paths:
        print("Processing:", image_path)

        features = extract_features(image_path)
        memory_bank.append(features)

    memory_bank = np.concatenate(memory_bank, axis=0)

    if len(memory_bank) > 10000:
        indices = np.random.default_rng(42).choice(
            len(memory_bank), 10000, replace=False
        )
        memory_bank = memory_bank[indices]

    memory_bank = memory_bank.astype(np.float32)

    os.makedirs(os.path.join(ROOT, "ml", "artifacts"), exist_ok=True)

    model_path = os.path.join(
        ROOT, "ml", "artifacts",
        f"patchcore_{category}.pkl"
    )

    with open(model_path, "wb") as file:
        pickle.dump(memory_bank, file)

    print("PatchCore memory bank saved:", model_path)
    print("Total feature patches:", len(memory_bank))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True)

    args = parser.parse_args()

    train(args.category)