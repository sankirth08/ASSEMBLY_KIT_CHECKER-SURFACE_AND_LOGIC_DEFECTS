import cv2
import numpy as np
from PIL import Image

def preprocess_image(image, size=(256, 256)):
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    else:
        image = np.asarray(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with three color channels.")

    image = cv2.resize(image, size)
    image = image.astype(np.float32) / 255.0

    return image


def save_preprocessed_image(image, output_path):
    image = (image * 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cv2.imwrite(output_path, image)