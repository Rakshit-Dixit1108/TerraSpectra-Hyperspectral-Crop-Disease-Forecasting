
"""
TerraSpectra - Model Management API

Provides endpoints to:
- Register trained models
- List registered models
- View model information
- Load registered models
- Delete registered models
- View model registry summary
"""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.model_registry import (
    ModelRegistryError,
    register_model,
    list_models,
    get_model_info,
    load_registered_model,
    delete_model,
    get_registry_summary,
)

router = APIRouter(
    prefix="/models",
    tags=["Model Management"]
)


class ModelRegistrationRequest(BaseModel):
    name: str = Field(
        min_length=1,
        max_length=50,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$"
    )

    algorithm: str = Field(
        default="RandomForestClassifier",
        max_length=100
    )

    accuracy: float | None = Field(
        default=None,
        ge=0,
        le=1
    )

    precision: float | None = Field(
        default=None,
        ge=0,
        le=1
    )

    recall: float | None = Field(
        default=None,
        ge=0,
        le=1
    )

    f1_score: float | None = Field(
        default=None,
        ge=0,
        le=1
    )


@router.get("/status")
def model_service_status():
    return {
        "service": "TerraSpectra Model Management",
        "status": "operational"
    }


@router.get("/")
def get_all_models():
    """List all registered models."""

    try:
        return {
            "success": True,
            "models": list_models()
        }

    except ModelRegistryError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@router.get("/summary")
def model_summary():
    """Get model registry statistics."""

    try:
        return {
            "success": True,
            "summary": get_registry_summary()
        }

    except ModelRegistryError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@router.get("/{model_id}")
def get_model_details(model_id: str):
    """Retrieve metadata for a selected model."""

    try:
        return {
            "success": True,
            "model": get_model_info(model_id)
        }

    except ModelRegistryError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.post("/{model_id}/load")
def load_model_endpoint(model_id: str):
    """
    Load a registered model into the backend process.

    This endpoint verifies that the model can be loaded.
    The loaded object is not returned to the client.
    """

    try:
        model = load_registered_model(model_id)

        return {
            "success": True,
            "model_id": model_id,
            "algorithm": type(model).__name__,
            "message": "Model loaded successfully."
        }

    except ModelRegistryError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.delete("/{model_id}")
def remove_model(model_id: str):
    """Delete a registered model."""

    try:
        return delete_model(model_id)

    except ModelRegistryError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.post("/register")
def register_existing_model(
    request: ModelRegistrationRequest
):
    """
    Register an existing model already stored by the backend.

    The actual model object must be supplied by trusted backend
    code. This endpoint does not accept serialized model uploads.
    """

    raise HTTPException(
        status_code=501,
        detail=(
            "Model registration requires an existing trained "
            "model object. Connect this endpoint to the training "
            "pipeline before using it."
        )
    )
