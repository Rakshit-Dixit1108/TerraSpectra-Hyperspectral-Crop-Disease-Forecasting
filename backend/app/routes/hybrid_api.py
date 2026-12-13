"""Prediction routes for the hybrid CNN+Transformer model.

/hybrid/predict       uses the model trained on mock data (stressed / healthy)
/hybrid/predict-real  uses the model trained on real Indian Pines data (16 crop classes)
"""

import io
import sys

import numpy as np
import torch
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.config import PROJECT_ROOT

# The server runs from the backend folder, so make src/models importable
sys.path.append(str(PROJECT_ROOT / "src" / "models"))
from hybrid import HybridCNNViT  # noqa: E402

router = APIRouter(prefix="/hybrid", tags=["Hybrid model"])

MODEL_PATH = PROJECT_ROOT / "models" / "hybrid_mock.pt"
REAL_MODEL_PATH = PROJECT_ROOT / "models" / "hybrid_indian_pines.pt"
N_BANDS = 10
N_REAL_CLASSES = 16
PATCH = 9
TILE = 25
CLASS_NAMES = [
    "Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
    "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats",
    "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat", "Woods",
    "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers",
]


def predict_cube(model, cube):
    """Classify every pixel, one tile at a time, and stitch the results."""
    h, w, _ = cube.shape
    half = PATCH // 2
    padded = np.pad(cube, ((half, half), (half, half), (0, 0)), mode="reflect")
    mask = np.zeros((h, w), dtype=np.uint8)

    for top in range(0, h, TILE):
        for left in range(0, w, TILE):
            bottom = min(top + TILE, h)
            right = min(left + TILE, w)
            patches = []
            for i in range(top, bottom):
                for j in range(left, right):
                    p = padded[i:i + PATCH, j:j + PATCH, :]
                    patches.append(p.transpose(2, 0, 1))
            x = torch.from_numpy(np.array(patches, dtype=np.float32)[:, None])
            with torch.no_grad():
                pred = model(x).argmax(1).numpy()
            mask[top:bottom, left:right] = pred.reshape(bottom - top, right - left)
    return mask


async def read_cube(file):
    """Read an uploaded .npy cube, check its shape and normalise each band."""
    if not file.filename or not file.filename.lower().endswith(".npy"):
        raise HTTPException(status_code=400, detail="Upload a .npy file.")

    try:
        cube = np.load(io.BytesIO(await file.read()), allow_pickle=False)
        cube = cube.astype(np.float32)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot read file: {exc}")

    if cube.ndim != 3 or cube.shape[2] != N_BANDS:
        raise HTTPException(
            status_code=422,
            detail=f"Expected shape (H, W, {N_BANDS}), got {list(cube.shape)}.",
        )

    # Same per-band normalisation as in training
    return (cube - cube.mean(axis=(0, 1))) / (cube.std(axis=(0, 1)) + 1e-8)


@router.get("/status")
def hybrid_status():
    return {
        "model_available": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "real_model_available": REAL_MODEL_PATH.exists(),
        "real_model_path": str(REAL_MODEL_PATH),
        "expects": f".npy cube with shape (height, width, {N_BANDS})",
    }


@router.post("/predict")
async def hybrid_predict(
    file: UploadFile = File(...),
    include_mask: bool = Query(default=False),
):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="hybrid_mock.pt not found.")

    cube = await read_cube(file)

    model = HybridCNNViT(n_bands=N_BANDS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    mask = predict_cube(model, cube)
    stressed = int(mask.sum())
    response = {
        "success": True,
        "shape": list(cube.shape),
        "tile_size": TILE,
        "stressed_pixels": stressed,
        "stressed_percent": round(100 * stressed / mask.size, 2),
        "note": "Model trained on mock data only.",
    }
    if include_mask:
        response["mask"] = mask.tolist()  # 0 = healthy, 1 = stressed
    return response


@router.post("/predict-real")
async def hybrid_predict_real(
    file: UploadFile = File(...),
    include_mask: bool = Query(default=False),
):
    """Predict the 16 crop classes with the model trained on real Indian Pines data."""
    if not REAL_MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="hybrid_indian_pines.pt not found.")

    cube = await read_cube(file)

    model = HybridCNNViT(n_bands=N_BANDS, n_classes=N_REAL_CLASSES)
    model.load_state_dict(torch.load(REAL_MODEL_PATH, map_location="cpu"))
    model.eval()

    mask = predict_cube(model, cube)  # class index 0..15 for every pixel
    classes, counts = np.unique(mask, return_counts=True)
    distribution = {CLASS_NAMES[int(c)]: int(n) for c, n in zip(classes, counts)}

    response = {
        "success": True,
        "shape": list(cube.shape),
        "tile_size": TILE,
        "predicted_class_pixels": distribution,
        "note": (
            "Model trained on the Indian Pines scene (crop types, not disease). "
            "Expects the 10-band PCA cube of that scene."
        ),
    }
    if include_mask:
        response["mask"] = (mask + 1).tolist()  # 1..16, same numbering as the labels
    return response