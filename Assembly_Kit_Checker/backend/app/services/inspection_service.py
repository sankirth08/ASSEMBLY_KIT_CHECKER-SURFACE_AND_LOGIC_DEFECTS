import io
import json
import logging
import sys
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.inspection_history import DEFAULT_DATABASE, save_inspection
from ml.anomaly_detection.predict_anomaly import predict
from ml.component_detection.detect_parts import detect_parts
from ml.preprocessing.image_loader import load_image
from ml.preprocessing.image_preprocessing import preprocess_image
from ml.rule_engine.count_rules import check_count_rules
from ml.rule_engine.explanation import generate_explanation
from ml.rule_engine.pairing_rules import check_pairing_rules
from ml.rule_engine.position_rules import check_position_rules


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "inspections" / "uploads"
RULE_CONFIG_PATH = PROJECT_ROOT / "data" / "annotations" / "assembly_rules.json"
YOLO_MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "artifacts"
    / "yolo"
    / "component_detector"
    / "weights"
    / "best.pt"
)
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_product_categories():
    categories = {
        path.stem.removesuffix("_memory_bank")
        for path in (PROJECT_ROOT / "ml" / "artifacts").glob("*_memory_bank.npy")
    }
    categories.update(
        path.stem.removeprefix("patchcore_")
        for path in (PROJECT_ROOT / "ml" / "artifacts").glob("patchcore_*.pkl")
    )
    categories.update(
        path.name
        for path in (PROJECT_ROOT / "data" / "raw").iterdir()
        if path.is_dir() and path.name != "mvtec_loco"
    )
    return sorted(categories)


def save_uploaded_image(contents, filename):
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Only JPG, JPEG, and PNG images are supported.")
    if not contents:
        raise ValueError("The uploaded image is empty.")
    if len(contents) > 10 * 1024 * 1024:
        raise ValueError("Image size must be 10 MB or less.")

    try:
        with Image.open(io.BytesIO(contents)) as candidate:
            candidate.verify()
        with Image.open(io.BytesIO(contents)) as candidate:
            image = candidate.convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a valid image.") from error

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    image_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{extension}"
    image.save(image_path)
    return image_path


def _read_rules(category):
    if not RULE_CONFIG_PATH.is_file():
        return None
    with RULE_CONFIG_PATH.open(encoding="utf-8") as file:
        configuration = json.load(file)
    category_rules = configuration.get(category)
    if category_rules is not None and not isinstance(category_rules, dict):
        raise ValueError(f"Rules for '{category}' must be a JSON object.")
    return category_rules


def _emit_progress(callback, message, value):
    if callback:
        callback(message, value)


def run_inspection(
    image_path,
    category,
    image_name=None,
    progress_callback: Callable[[str, float], None] | None = None,
):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if category not in get_product_categories():
        raise ValueError(f"Unknown product category: {category}")

    _emit_progress(progress_callback, "Loading and validating image", 0.08)
    image = load_image(str(image_path))
    preprocessed = preprocess_image(image)
    image_dimensions = f"{image.width} × {image.height} px"

    surface_result = None
    surface_error = None
    try:
        _emit_progress(progress_callback, "Running PatchCore anomaly detection", 0.28)
        surface_result = predict(
            str(image_path),
            category,
            preprocessed_image=preprocessed,
        )
    except FileNotFoundError as error:
        surface_error = str(error)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        LOGGER.exception("PatchCore inference failed for %s", image_path)
        surface_error = f"{type(error).__name__}: {error}"

    detection_result = None
    detection_error = None
    visualization_path = OUTPUT_DIR / "predictions" / "component_detection" / (
        f"{uuid.uuid4().hex}_detections.jpg"
    )
    try:
        _emit_progress(progress_callback, "Running YOLO component detection", 0.52)
        detection_result = detect_parts(
            str(image_path),
            model_path=str(YOLO_MODEL_PATH),
            visualization_path=str(visualization_path),
        )
    except FileNotFoundError as error:
        detection_error = str(error)
    except ImportError as error:
        detection_error = str(error)
    except (OSError, RuntimeError, ValueError) as error:
        LOGGER.exception("Component detection failed for %s", image_path)
        detection_error = f"{type(error).__name__}: {error}"

    detections = detection_result or []
    component_counts = dict(Counter(item["class_name"] for item in detections))
    count_results = []
    position_results = []
    pairing_results = []
    rules_configured = False
    rule_error = None

    try:
        category_rules = _read_rules(category)
        if category_rules is not None:
            expected_counts = category_rules.get("expected_counts", {})
            configured_pairings = category_rules.get("pairing_rules", [])
            configured_positions = category_rules.get("position_rules", [])
            if not isinstance(expected_counts, dict):
                raise ValueError("expected_counts must be a JSON object.")
            if not isinstance(configured_pairings, list):
                raise ValueError("pairing_rules must be a JSON array.")
            if not isinstance(configured_positions, list):
                raise ValueError("position_rules must be a JSON array.")
            rules_configured = bool(
                expected_counts or configured_pairings or configured_positions
            )
            if detection_result is not None and rules_configured:
                _emit_progress(progress_callback, "Validating assembly rules", 0.76)
                count_results = check_count_rules(detections, expected_counts)
                pairing_results = check_pairing_rules(
                    detections, configured_pairings
                )
                position_results = check_position_rules(
                    detections,
                    configured_positions,
                    image.size,
                )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        LOGGER.exception("Could not load or apply assembly rules for %s", category)
        rule_error = f"{type(error).__name__}: {error}"

    rule_results = count_results + position_results + pairing_results
    rule_failures = [item for item in rule_results if item["status"] == "FAIL"]
    explanations = (
        generate_explanation(count_results, position_results, pairing_results)
        if rules_configured and detection_result is not None and not rule_error
        else []
    )

    surface_status = (
        surface_result["status"] if surface_result else "UNAVAILABLE"
    )
    if surface_result and surface_status == "ANOMALY":
        explanations.append(
            "Surface anomaly detected: score "
            f"{surface_result['anomaly_score']:.3f} meets or exceeds the "
            f"configured threshold {surface_result['threshold']:.3f}."
        )
    if surface_error:
        explanations.append(f"Surface inspection unavailable: {surface_error}")
    if detection_error:
        explanations.append(f"Component detection unavailable: {detection_error}")
    if rule_error:
        explanations.append(f"Assembly rule validation failed: {rule_error}")
    elif not rules_configured:
        explanations.append(
            "Assembly rules are not configured. Add this product category to "
            f"{RULE_CONFIG_PATH.relative_to(PROJECT_ROOT)}."
        )
    if detection_result is not None and not detections:
        explanations.append("YOLO completed successfully but detected no components.")

    if surface_status == "ANOMALY" or rule_failures:
        final_status = "FAIL"
    elif (
        surface_status == "NORMAL"
        and detection_result is not None
        and rules_configured
        and not rule_error
        and not rule_failures
    ):
        final_status = "PASS"
    else:
        final_status = "INCOMPLETE"

    _emit_progress(progress_callback, "Saving inspection report", 0.92)
    serializable_surface = None
    if surface_result:
        serializable_surface = {
            key: value
            for key, value in surface_result.items()
            if key != "anomaly_map"
        }
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "kit": category,
        "image_name": image_name or image_path.name,
        "image_path": str(image_path),
        "image_dimensions": image_dimensions,
        "final_status": final_status,
        "decision": final_status,
        "surface_status": surface_status,
        "surface_result": serializable_surface,
        "anomaly_score": (
            surface_result["anomaly_score"] if surface_result else None
        ),
        "anomaly_threshold": (
            surface_result["threshold"] if surface_result else None
        ),
        "anomaly_heatmap": surface_result["heatmap"] if surface_result else None,
        "anomaly_regions": (
            surface_result["anomaly_regions"] if surface_result else []
        ),
        "surface_error": surface_error,
        "component_status": (
            "AVAILABLE" if detection_result is not None else "UNAVAILABLE"
        ),
        "component_error": detection_error,
        "component_visualization": (
            str(visualization_path) if detection_result is not None else None
        ),
        "detections": detections,
        "component_counts": component_counts,
        "rules_status": (
            "ERROR" if rule_error else "AVAILABLE" if rules_configured else "UNCONFIGURED"
        ),
        "rules_configured": rules_configured,
        "rules_config_path": str(RULE_CONFIG_PATH),
        "rules_error": rule_error,
        "count_results": count_results,
        "position_results": position_results,
        "pairing_results": pairing_results,
        "rule_failures": rule_failures,
        "explanations": explanations,
    }
    saved_record = save_inspection(DEFAULT_DATABASE, record)
    _emit_progress(progress_callback, "Inspection report saved", 1.0)
    return saved_record