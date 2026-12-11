import os
import argparse
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def train_detector(epochs=50, imgsz=640):
    data_yaml = os.path.join(
        ROOT, "data", "annotations", "data.yaml"
    )

    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            "YOLO data.yaml not found. Create your annotated dataset first."
        )

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        project=os.path.join(ROOT, "ml", "artifacts", "yolo"),
        name="component_detector",
        exist_ok=True
    )

    best_model = os.path.join(
        ROOT, "ml", "artifacts", "yolo",
        "component_detector", "weights", "best.pt"
    )

    print("Training completed.")
    print("Best model:", best_model)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()

    train_detector(args.epochs, args.imgsz)