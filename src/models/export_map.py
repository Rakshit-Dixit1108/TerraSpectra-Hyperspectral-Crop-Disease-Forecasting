"""Export the Indian Pines prediction map as a JS file for the heatmap page."""

import json
from pathlib import Path

import numpy as np
import torch

from hybrid import HybridCNNViT
from train_real import BLOCK, N_CLASSES, make_patches

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "hybrid_indian_pines.pt"
OUT_PATH = PROJECT_ROOT / "frontend" / "indian_pines_map.js"

if __name__ == "__main__":
    cube = np.load(DATA_DIR / "indian_pines_pca.npy")
    labels = np.load(DATA_DIR / "indian_pines_labels.npy")
    cube = (cube - cube.mean(axis=(0, 1))) / (cube.std(axis=(0, 1)) + 1e-8)
    h, w = labels.shape

    coords = [(i, j) for i in range(h) for j in range(w)]
    x = make_patches(cube, coords)
    model = HybridCNNViT(n_bands=10, n_classes=N_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = torch.cat(
            [model(x[k:k + 512]).argmax(1) for k in range(0, len(x), 512)]
        ).numpy()
    pred_map = pred.reshape(h, w) + 1

    # Same spatial split as train_real.py
    blocks_per_side = int(np.ceil(h / BLOCK))
    rng = np.random.default_rng(42)
    train_blocks = rng.permutation(blocks_per_side ** 2)[: int(0.7 * blocks_per_side ** 2)]
    ii, jj = np.indices((h, w))
    is_train = np.isin((ii // BLOCK) * blocks_per_side + (jj // BLOCK), train_blocks)

    labelled = labels > 0
    test_pixels = labelled & ~is_train
    correct = pred_map == labels

    status = np.zeros((h, w), dtype=int)  # 0 unlabelled
    status[labelled & is_train] = 1       # 1 training area
    status[test_pixels & correct] = 2     # 2 test, correct
    status[test_pixels & ~correct] = 3    # 3 test, wrong

    data = {
        "height": h,
        "width": w,
        "truth": labels.tolist(),
        "pred": pred_map.tolist(),
        "status": status.tolist(),
        "test_accuracy": round(float(correct[test_pixels].mean()), 3),
    }
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text("window.MAP_DATA = " + json.dumps(data) + ";", encoding="utf-8")
    print("Saved:", OUT_PATH, "| test accuracy:", data["test_accuracy"])