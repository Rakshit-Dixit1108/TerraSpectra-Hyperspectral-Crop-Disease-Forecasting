
"""
TerraSpectra - Model Comparison Service

Compares machine-learning models using standard
classification metrics and training time.
"""

from typing import Any
from time import perf_counter

import numpy as np

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split


class ModelComparisonError(Exception):
    """Raised when model comparison fails."""
    pass


def validate_dataset(X, y):
    """Validate feature data and target labels."""

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ModelComparisonError(
            "Feature data must be a two-dimensional array."
        )

    if y.ndim != 1:
        raise ModelComparisonError(
            "Target labels must be a one-dimensional array."
        )

    if len(X) != len(y):
        raise ModelComparisonError(
            "Feature and target sample counts do not match."
        )

    if len(X) < 4:
        raise ModelComparisonError(
            "At least four samples are required."
        )

    if not np.issubdtype(X.dtype, np.number):
        raise ModelComparisonError(
            "Features must contain numerical values."
        )

    if not np.isfinite(X).all():
        raise ModelComparisonError(
            "Features contain NaN or infinite values."
        )

    if len(np.unique(y)) < 2:
        raise ModelComparisonError(
            "At least two target classes are required."
        )

    if not np.isfinite(y).all() if np.issubdtype(y.dtype, np.number) else False:
        raise ModelComparisonError(
            "Target labels contain invalid values."
        )

    return X, y


def calculate_metrics(y_true, y_pred):
    """Calculate classification performance metrics."""

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        )
    }


def compare_models(
    models: dict[str, Any],
    X,
    y,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict[str, Any]:
    """
    Train and compare multiple classification models.

    Args:
        models: Dictionary of model names and sklearn estimators.
        X: Feature matrix.
        y: Target labels.
        test_size: Fraction reserved for testing.
        random_state: Reproducibility seed.

    Returns:
        Comparison results and the best-performing model name.
    """

    X, y = validate_dataset(X, y)

    if not models:
        raise ModelComparisonError(
            "No models provided for comparison."
        )

    if not 0 < test_size < 1:
        raise ModelComparisonError(
            "test_size must be between 0 and 1."
        )

    class_counts = np.unique(
        y,
        return_counts=True
    )[1]

    if class_counts.min() < 2:
        raise ModelComparisonError(
            "Each class needs at least two samples for stratified splitting."
        )

    test_count = int(np.ceil(len(y) * test_size))
    train_count = len(y) - test_count

    if test_count < len(class_counts) or train_count < len(class_counts):
        raise ModelComparisonError(
            "Dataset is too small for a stratified train/test split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    results = {}
    trained_models = {}

    for model_name, estimator in models.items():

        try:
            model = clone(estimator)

            start_time = perf_counter()

            model.fit(
                X_train,
                y_train
            )

            training_time = perf_counter() - start_time

            predictions = model.predict(X_test)

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            labels = np.unique(y)

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=labels
            )

            report = classification_report(
                y_test,
                predictions,
                labels=labels,
                output_dict=True,
                zero_division=0
            )

            results[model_name] = {
                **metrics,
                "training_time_seconds": round(
                    training_time,
                    4
                ),
                "confusion_matrix": matrix.tolist(),
                "classification_report": report,
                "status": "success"
            }

            trained_models[model_name] = model

        except Exception as error:
            results[model_name] = {
                "status": "failed",
                "error": str(error)
            }

    successful_models = {
        name: result
        for name, result in results.items()
        if result["status"] == "success"
    }

    if not successful_models:
        raise ModelComparisonError(
            "All model training attempts failed."
        )

    best_model_name = max(
        successful_models,
        key=lambda name: successful_models[name]["f1_score"]
    )

    return {
        "success": True,
        "comparison_metric": "weighted_f1_score",
        "best_model": best_model_name,
        "best_model_metrics": successful_models[best_model_name],
        "total_models": len(models),
        "successful_models": len(successful_models),
        "failed_models": len(models) - len(successful_models),
        "results": results,
        "_trained_models": trained_models
    }

