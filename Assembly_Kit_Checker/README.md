# Assembly Kit Checker

Industrial quality inspection dashboard for PatchCore surface anomaly scoring,
YOLO component detection, and configurable assembly-rule validation.

## Run the dashboard

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

The dashboard writes uploaded inspection images, heatmaps, detector overlays,
and its SQLite inspection history under `outputs/`.

## Model and rule prerequisites

- PatchCore memory banks are read from `ml/artifacts/<category>_memory_bank.npy`
  or `ml/artifacts/patchcore_<category>.pkl`. The feature extractor is
  ResNet50 layer 3 (1,024 channels), and per-category decision thresholds are
  read from `outputs/reports/anomaly_thresholds.csv`.
- Train/retrain a PatchCore bank with
  `python -m ml.anomaly_detection.train_patchcore --category <category>`.
- YOLO inference requires trained weights at
  `ml/artifacts/yolo/component_detector/weights/best.pt`, the `ultralytics`
  package, labeled images, and `data/annotations/data.yaml`. Train with
  `python -m ml.component_detection.train_detector`.
- Assembly rules are optional and must be explicitly defined in
  `data/annotations/assembly_rules.json`. Example:

```json
{
  "breakfast_box": {
    "expected_counts": {"bread": 1, "fruit": 1},
    "pairing_rules": [
      {
        "component_a": "bread",
        "component_b": "fruit",
        "relationship": "near",
        "max_distance": 150
      }
    ],
    "position_rules": [
      {
        "component": "bread",
        "x_range": [0.1, 0.45],
        "y_range": [0.1, 0.45]
      }
    ]
  }
}
```

Positions use normalized image coordinates in the `[0, 1]` range. Pairing
distance is measured in image pixels. A final PASS is reported only when a
thresholded PatchCore result, YOLO detections, and configured rule checks all
complete successfully. Missing prerequisites produce an explicit incomplete
result; the application does not fabricate predictions.

## FastAPI

Run the same shared inspection service over HTTP with:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The `POST /inspect` endpoint accepts a `file` upload and a `category` form field.