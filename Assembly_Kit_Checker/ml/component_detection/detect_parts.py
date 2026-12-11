import os
import json
import argparse
import uuid

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def detect_parts(image_path, model_path=None, visualization_path=None):
    if model_path is None:
        model_path = os.path.join(
            ROOT, "ml", "artifacts", "yolo",
            "component_detector", "weights", "best.pt"
        )

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"YOLO model not found at {model_path}. "
            "Add annotated images and data/annotations/data.yaml, then run "
            "python -m ml.component_detection.train_detector."
        )

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as error:
        raise ImportError(
            "The ultralytics package is required for component detection. "
            "Install project dependencies with: pip install -r requirements.txt"
        ) from error

    model = YOLO(model_path)

    results = model.predict(
        source=image_path,
        conf=0.25,
        save=False,
    )

    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": float(box.conf[0]),
                "bbox": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ]
            })

    output_dir = os.path.join(ROOT, "outputs", "predictions", "component_detection")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{uuid.uuid4().hex}_detected_parts.json")

    with open(output_path, "w") as file:
        json.dump(detections, file, indent=4)

    if visualization_path:
        os.makedirs(os.path.dirname(visualization_path), exist_ok=True)
        plotted_image = results[0].plot()
        if not cv2.imwrite(visualization_path, plotted_image):
            raise OSError(f"Could not save component visualization: {visualization_path}")

    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default=None)

    args = parser.parse_args()

    detect_parts(args.image, args.model)