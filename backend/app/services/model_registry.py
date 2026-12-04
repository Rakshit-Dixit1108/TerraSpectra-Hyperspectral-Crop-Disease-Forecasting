
"""
TerraSpectra - Model Registry Service

Manages trained machine-learning models:
- Register and save models
- List available models
- Load registered models
- Retrieve model metadata
- Delete registered models
"""

import json
import os
import re
import uuid

from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib

from app.config import PROJECT_ROOT


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_DIR = PROJECT_ROOT / "models"
REGISTRY_FILE = MODEL_DIR / "model_registry.json"


class ModelRegistryError(Exception):
    """Raised when a model registry operation fails."""
    pass


# --------------------------------------------------
# DIRECTORY AND REGISTRY HELPERS
# --------------------------------------------------

def initialize_registry():
    """Create the model directory and registry if necessary."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not REGISTRY_FILE.exists():
        REGISTRY_FILE.write_text(
            json.dumps({"models": {}}, indent=4),
            encoding="utf-8"
        )


def read_registry() -> dict[str, Any]:
    """Read registered model information."""

    initialize_registry()

    try:
        with REGISTRY_FILE.open(
            "r",
            encoding="utf-8"
        ) as registry:
            data = json.load(registry)

        if not isinstance(data, dict):
            raise ModelRegistryError(
                "Invalid model registry format."
            )

        if not isinstance(data.get("models"), dict):
            raise ModelRegistryError(
                "Model registry is missing its models section."
            )

        return data

    except json.JSONDecodeError as error:
        raise ModelRegistryError(
            "Model registry JSON is corrupted."
        ) from error


def write_registry(data: dict[str, Any]):
    """Safely update the registry JSON file."""

    initialize_registry()

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            dir=MODEL_DIR,
            delete=False
        ) as temp_file:

            json.dump(
                data,
                temp_file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

            temp_path = temp_file.name

        os.replace(
            temp_path,
            REGISTRY_FILE
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def validate_model_name(model_name: str) -> str:
    """Validate a model name and prevent unsafe filenames."""

    if not isinstance(model_name, str):
        raise ModelRegistryError(
            "Model name must be a string."
        )

    model_name = model_name.strip()

    if not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}",
        model_name
    ):
        raise ModelRegistryError(
            "Model name must contain 1-50 characters "
            "and use only letters, numbers, hyphens, "
            "or underscores."
        )

    return model_name


def get_model_path(model_id: str) -> Path:
    """Return the path of a registered model."""

    return MODEL_DIR / f"{model_id}.joblib"


# --------------------------------------------------
# REGISTER AND SAVE MODEL
# --------------------------------------------------

def register_model(
    model: Any,
    model_name: str,
    metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Save a trained model and register its metadata.

    Args:
        model: Trained machine-learning model.
        model_name: Unique model name.
        metadata: Optional information such as accuracy,
                  algorithm, precision, and recall.

    Returns:
        Registered model information.
    """

    model_name = validate_model_name(model_name)

    if metadata is None:
        metadata = {}

    if not isinstance(metadata, dict):
        raise ModelRegistryError(
            "Model metadata must be a dictionary."
        )

    try:
        json.dumps(
            metadata,
            allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ModelRegistryError(
            "Metadata must contain valid JSON-compatible values."
        ) from error

    registry = read_registry()

    existing_names = [
        item.get("name")
        for item in registry["models"].values()
    ]

    if model_name in existing_names:
        raise ModelRegistryError(
            f"Model '{model_name}' is already registered."
        )

    model_id = uuid.uuid4().hex

    model_path = get_model_path(model_id)
    temp_path = None

    try:
        with NamedTemporaryFile(
            suffix=".joblib",
            dir=MODEL_DIR,
            delete=False
        ) as temp_file:
            temp_path = temp_file.name

        joblib.dump(
            model,
            temp_path
        )

        os.replace(
            temp_path,
            model_path
        )

    except Exception as error:
        raise ModelRegistryError(
            f"Unable to save model: {str(error)}"
        ) from error

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    model_record = {
        "model_id": model_id,
        "name": model_name,
        "file": model_path.name,
        "algorithm": metadata.get(
            "algorithm",
            type(model).__name__
        ),
        "metadata": metadata,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "registered"
    }

    try:
        registry["models"][model_id] = model_record
        write_registry(registry)

    except Exception:
        if model_path.exists():
            model_path.unlink()
        raise

    return model_record


# --------------------------------------------------
# LIST MODELS
# --------------------------------------------------

def list_models() -> list[dict[str, Any]]:
    """Return information about all registered models."""

    registry = read_registry()

    return list(
        registry["models"].values()
    )


# --------------------------------------------------
# GET MODEL INFORMATION
# --------------------------------------------------

def get_model_info(
    model_id: str
) -> dict[str, Any]:
    """Retrieve metadata for a registered model."""

    registry = read_registry()

    model_record = registry["models"].get(
        model_id
    )

    if model_record is None:
        raise ModelRegistryError(
            f"Model '{model_id}' is not registered."
        )

    return model_record


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_registered_model(
    model_id: str
) -> Any:
    """Load a model using its registry ID."""

    model_record = get_model_info(model_id)

    model_path = get_model_path(model_id)

    if model_path.name != model_record.get("file"):
        raise ModelRegistryError(
            "Model registry file information is invalid."
        )

    if not model_path.exists():
        raise ModelRegistryError(
            "Registered model file does not exist."
        )

    try:
        return joblib.load(model_path)

    except Exception as error:
        raise ModelRegistryError(
            f"Unable to load model: {str(error)}"
        ) from error


# --------------------------------------------------
# DELETE MODEL
# --------------------------------------------------

def delete_model(
    model_id: str
) -> dict[str, Any]:
    """Delete a registered model and its model file."""

    registry = read_registry()

    model_record = registry["models"].get(
        model_id
    )

    if model_record is None:
        raise ModelRegistryError(
            f"Model '{model_id}' is not registered."
        )

    model_path = get_model_path(model_id)

    if model_path.name != model_record.get("file"):
        raise ModelRegistryError(
            "Model registry file information is invalid."
        )

    if model_path.exists():
        model_path.unlink()

    del registry["models"][model_id]

    write_registry(registry)

    return {
        "success": True,
        "message": "Model deleted successfully.",
        "model_id": model_id,
        "model_name": model_record["name"]
    }


# --------------------------------------------------
# REGISTRY SUMMARY
# --------------------------------------------------

def get_registry_summary() -> dict[str, Any]:
    """Return an overview of registered models."""

    models = list_models()

    return {
        "total_models": len(models),
        "registered_models": [
            {
                "model_id": model["model_id"],
                "name": model["name"],
                "algorithm": model["algorithm"],
                "created_at": model["created_at"]
            }
            for model in models
        ],
        "storage_directory": str(MODEL_DIR)
    }
