
"""
TerraSpectra - Visualization API Routes

Provides endpoints for generating:
1. Mean spectral signature
2. Spectral band statistics
3. Selected hyperspectral band image
4. NDVI vegetation map
"""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.services.data_loader import load_hyperspectral_data
from app.services.visualization import (
    VisualizationError,
    generate_visualization_report,
)

router = APIRouter(
    prefix="/visualization",
    tags=["Visualization"]
)

SUPPORTED_EXTENSIONS = {".npy", ".npz", ".tif", ".tiff"}
MAX_UPLOAD_SIZE = 100 * 1024 * 1024


@router.get("/status")
def visualization_status():
    return {
        "service": "TerraSpectra Visualization",
        "status": "operational",
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_size_mb": 100
    }


@router.post("/report")
async def create_visualization_report(
    file: UploadFile = File(...),
    selected_band_index: int = Query(0, ge=0),
    red_band_index: int | None = Query(None, ge=0),
    nir_band_index: int | None = Query(None, ge=0),
):
    """
    Upload a hyperspectral cube and generate visualization images.

    Band indices are zero-based.
    Supply both red_band_index and nir_band_index to generate NDVI.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unsupported file format.",
                "supported_formats": sorted(SUPPORTED_EXTENSIONS)
            }
        )

    if (red_band_index is None) != (nir_band_index is None):
        raise HTTPException(
            status_code=400,
            detail="Provide both red_band_index and nir_band_index for NDVI."
        )

    temp_path = None

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 100 MB upload limit."
            )

        with NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        cube = load_hyperspectral_data(temp_path)

        if selected_band_index >= cube.shape[2]:
            raise HTTPException(
                status_code=400,
                detail=f"Selected band must be between 0 and {cube.shape[2] - 1}."
            )

        if red_band_index is not None:
            if red_band_index >= cube.shape[2] or nir_band_index >= cube.shape[2]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Red and NIR band indices must be between 0 and {cube.shape[2] - 1}."
                )

        report = generate_visualization_report(
            cube=cube,
            selected_band_index=selected_band_index,
            red_band_index=red_band_index,
            nir_band_index=nir_band_index
        )

        return {
            "success": True,
            "filename": Path(file.filename).name,
            "message": "Visualizations generated successfully.",
            "report": report
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError, VisualizationError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Visualization generation failed: {str(error)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
