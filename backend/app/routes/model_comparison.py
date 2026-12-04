
import json
from io import BytesIO

import numpy as np

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.services.model_comparison import (
    compare_models,
    ModelComparisonError,
)


router = APIRouter(
    prefix="/model-comparison",
    tags=["Model Comparison"],
)

MAX_UPLOAD_SIZE = 100 * 1024 * 1024

ALLOWED_MODELS = {
    "random_forest",
    "decision_tree",
    "svm",
    "logistic_regression",
}


def create_models(selected_models):
    """Create approved machine-learning models."""

    available_models = {
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=42,
        ),
        "svm": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf"),
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
    }

    return {
        name: available_models[name]
        for name in selected_models
    }


@router.get("/status")
def comparison_status():
    return {
        "service": "Model Comparison",
        "status": "operational",
        "supported_models": sorted(ALLOWED_MODELS),
    }


@router.post("/compare")
async def compare_uploaded_models(
    file: UploadFile = File(...),
    models: str = Form(
        default='["random_forest", "decision_tree", "svm"]'
    ),
):
    """
    Compare selected machine-learning models.

    Expected NPZ file:
        X = feature matrix
        y = target labels
    """

    if not file.filename or not file.filename.lower().endswith(".npz"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an NPZ file containing X and y arrays.",
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 100 MB limit.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    try:
        selected_models = json.loads(models)

        if not isinstance(selected_models, list):
            raise ValueError("Models must be provided as a JSON list.")

        if len(selected_models) < 2:
            raise ValueError("Select at least two models for comparison.")

        if len(selected_models) != len(set(selected_models)):
            raise ValueError("Duplicate model names are not allowed.")

        invalid_models = set(selected_models) - ALLOWED_MODELS

        if invalid_models:
            raise ValueError(
                f"Unsupported models: {sorted(invalid_models)}"
            )

        with np.load(BytesIO(content), allow_pickle=False) as dataset:
            if "X" not in dataset.files or "y" not in dataset.files:
                raise ValueError(
                    "NPZ file must contain arrays named X and y."
                )

            X = np.asarray(dataset["X"])
            y = np.asarray(dataset["y"])

        if X.ndim != 2:
            raise ValueError(
                "X must be a 2D feature matrix."
            )

        if y.ndim != 1:
            raise ValueError(
                "y must be a 1D target-label array."
            )

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        estimators = create_models(selected_models)

        result = compare_models(estimators, X, y)

        # Remove trained model objects because they cannot be
        # directly converted into a JSON API response.
        result.pop("_trained_models", None)

        return {
            "status": "success",
            "message": "Model comparison completed.",
            "selected_models": selected_models,
            "comparison": result,
        }

    except ModelComparisonError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model comparison failed: {str(error)}",
        )

    finally:
        await file.close()
