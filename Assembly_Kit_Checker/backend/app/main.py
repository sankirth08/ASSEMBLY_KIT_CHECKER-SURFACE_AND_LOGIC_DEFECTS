
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Assembly Kit Checker API",
    description="AI-Based Manufacturing Quality Inspection System",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "backend" / "app" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def home():

    return {
        "message": "Assembly Kit Checker API is running",
        "project": "Assembly Kit Checker",
        "status": "Active"
    }


@app.get("/health")
def health():

    return {
        "status": "Healthy",
        "timestamp": datetime.now().isoformat()
    }


def check_count(expected, detected):

    errors = []

    for component, expected_count in expected.items():

        actual_count = detected.get(component, 0)

        if actual_count < expected_count:

            errors.append(
                f"Missing {expected_count - actual_count} {component}"
            )

        elif actual_count > expected_count:

            errors.append(
                f"Extra {actual_count - expected_count} {component}"
            )

    return errors


def check_position(position_errors):

    errors = []

    for component, incorrect in position_errors.items():

        if incorrect:

            errors.append(
                f"{component} is in the wrong position"
            )

    return errors


def check_pairing(pairing_errors):

    errors = []

    for pair, incorrect in pairing_errors.items():

        if incorrect:

            errors.append(
                f"{pair} pairing is incomplete"
            )

    return errors


@app.post("/inspect")
async def inspect_assembly(
    file: UploadFile = File(...)
):

    allowed_extensions = {".jpg", ".jpeg", ".png"}
    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    image_path = UPLOAD_DIR / (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{extension}"
    )

    try:

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be 10 MB or less"
            )

        image_array = np.frombuffer(contents, np.uint8)

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file"
            )

        if not cv2.imwrite(str(image_path), image):
            raise HTTPException(
                status_code=500,
                detail="Could not save uploaded image"
            )

        return {
            "project": "Assembly Kit Checker",
            "model_status": "Model Not Trained",
            "inspection_time": datetime.now().isoformat(),
            "image_name": file.filename,
            "image_size": {
                "width": int(image.shape[1]),
                "height": int(image.shape[0])
            },
            "surface_status": "Model Not Trained",
            "count_results": None,
            "position_results": "Not implemented",
            "pairing_results": "Not implemented",
            "explanations": [
                "The image was validated and stored, but no trained inference "
                "pipeline is connected. No inspection prediction was generated."
            ],
            "final_status": "NOT_EVALUATED"
        }

    finally:

        await file.close()


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.inspection import router as inspection_router


app = FastAPI(
    title="Assembly Kit Checker API",
    description="AI-based manufacturing quality inspection system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(inspection_router)


@app.get("/")
def home():
    return {
        "message": "Assembly Kit Checker API is running",
        "project": "Assembly Kit Checker",
        "status": "Active",
    }


@app.get("/health")
def health():
    return {"status": "Healthy", "timestamp": datetime.now().astimezone().isoformat()}
