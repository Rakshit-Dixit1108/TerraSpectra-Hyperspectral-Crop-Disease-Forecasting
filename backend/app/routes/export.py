
"""
TerraSpectra - Report Export API

Provides endpoints for exporting visualization
and dataset analysis reports.
"""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.visualization_export import (
    ExportError,
    export_visualizations_as_pdf,
    export_analysis_summary,
    sanitize_filename,
)

router = APIRouter(
    prefix="/export",
    tags=["Report Export"]
)

EXPORT_DIR = (
    Path(__file__).resolve().parents[2]
    / "exports"
)

MAX_IMAGES = 20
MAX_IMAGE_LENGTH = 15 * 1024 * 1024


class PDFExportRequest(BaseModel):
    title: str = Field(
        default="TerraSpectra Visualization Report",
        max_length=150
    )

    filename: str = Field(
        default="terraspectra_visualizations",
        max_length=100
    )

    visualizations: dict[str, str]


class AnalysisExportRequest(BaseModel):
    title: str = Field(
        default="TerraSpectra Dataset Analysis",
        max_length=150
    )

    filename: str = Field(
        default="terraspectra_analysis",
        max_length=100
    )

    analysis: dict


def prepare_export_directory():
    """Create export directory if it does not exist."""

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


@router.get("/status")
def export_status():
    return {
        "service": "TerraSpectra Report Export",
        "status": "operational",
        "supported_formats": ["PDF", "TXT"]
    }


@router.post("/pdf")
def create_pdf_report(request: PDFExportRequest):
    """
    Generate a PDF containing supplied Base64 PNG visualizations.
    Returns a downloadable PDF.
    """

    if not request.visualizations:
        raise HTTPException(
            status_code=400,
            detail="No visualizations supplied."
        )

    if len(request.visualizations) > MAX_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"A maximum of {MAX_IMAGES} images is allowed."
        )

    if any(
        len(image_data) > MAX_IMAGE_LENGTH
        for image_data in request.visualizations.values()
    ):
        raise HTTPException(
            status_code=413,
            detail="An image exceeds the allowed size."
        )

    prepare_export_directory()

    filename = sanitize_filename(request.filename)
    output_path = EXPORT_DIR / f"{filename}.pdf"

    try:
        export_visualizations_as_pdf(
            visualizations=request.visualizations,
            output_path=output_path,
            title=request.title
        )

        return FileResponse(
            path=output_path,
            media_type="application/pdf",
            filename=f"{filename}.pdf"
        )

    except ExportError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@router.post("/analysis")
def create_analysis_report(request: AnalysisExportRequest):
    """
    Generate a downloadable text report from dataset analysis.
    """

    prepare_export_directory()

    filename = sanitize_filename(request.filename)
    output_path = EXPORT_DIR / f"{filename}.txt"

    try:
        export_analysis_summary(
            analysis=request.analysis,
            output_path=output_path,
            title=request.title
        )

        return FileResponse(
            path=output_path,
            media_type="text/plain",
            filename=f"{filename}.txt"
        )

    except ExportError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@router.post("/json")
def create_json_report(request: AnalysisExportRequest):
    """
    Generate a downloadable JSON analysis report.
    """

    prepare_export_directory()

    filename = sanitize_filename(request.filename)
    output_path = EXPORT_DIR / f"{filename}.json"

    try:
        with output_path.open(
            "w",
            encoding="utf-8"
        ) as report:
            json.dump(
                request.analysis,
                report,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        return FileResponse(
            path=output_path,
            media_type="application/json",
            filename=f"{filename}.json"
        )

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Analysis data is not valid JSON: {error}"
        )
