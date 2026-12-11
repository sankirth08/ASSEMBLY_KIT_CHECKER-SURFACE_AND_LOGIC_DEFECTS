from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.services.inspection_service import (
    get_product_categories,
    run_inspection,
    save_uploaded_image,
)


router = APIRouter()


@router.post("/inspect")
async def inspect_assembly(
    category: str = Form(...),
    file: UploadFile = File(...),
):
    if category not in get_product_categories():
        raise HTTPException(status_code=400, detail=f"Unknown product category: {category}")
    try:
        contents = await file.read()
        image_path = save_uploaded_image(contents, file.filename or "")
        return run_inspection(
            image_path,
            category,
            image_name=file.filename or image_path.name,
        )
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        await file.close()