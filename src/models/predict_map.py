"""Draw the real Indian Pines prediction map with the saved hybrid model."""

from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from hybrid import HybridCNNViT  # noqa: E402
from train_real import BLOCK, N_CLASSES, make_patches  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "hybrid_indian_pines.pt"
OUT_PATH = PROJECT_ROOT / "reports" / "indian_pines_prediction.png"

if __name__ == "__main__":
    cube = np.load(DATA_DIR / "indian_pines_pca.npy")
    labels = np.load(DATA_DIR / "indian_pines_labels.npy")
    cube = (cube - cube.mean(axis=(0, 1))) / (cube.std(axis=(0, 1)) + 1e-8)
    h, w = labels.shape

    # Predict every pixel of the scene
    coords = [(i, j) for i in range(h) for j in range(w)]
    x = make_patches(cube, coords)
    model = HybridCNNViT(n_bands=10, n_classes=N_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = torch.cat(
            [model(x[k:k + 512]).argmax(1) for k in range(0, len(x), 512)]
        ).numpy()
    pred_map = pred.reshape(h, w) + 1  # classes 1..16, like the labels

    # Rebuild the same spatial split that train_real.py used
    blocks_per_side = int(np.ceil(h / BLOCK))
    rng = np.random.default_rng(42)
    train_blocks = rng.permutation(blocks_per_side ** 2)[: int(0.7 * blocks_per_side ** 2)]
    ii, jj = np.indices((h, w))
    block_map = (ii // BLOCK) * blocks_per_side + (jj // BLOCK)
    is_train = np.isin(block_map, train_blocks)

    labelled = labels > 0
    test_pixels = labelled & ~is_train
    correct = pred_map == labels

    status = np.zeros((h, w), dtype=int)  # 0 unlabelled
    status[labelled & is_train] = 1       # 1 train area
    status[test_pixels & correct] = 2     # 2 test, correct
    status[test_pixels & ~correct] = 3    # 3 test, wrong

    accuracy = correct[test_pixels].mean()
    print(f"Test-area accuracy: {accuracy:.3f} on {int(test_pixels.sum())} pixels")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.ma.masked_equal(labels, 0), cmap="nipy_spectral", vmin=1, vmax=16)
    axes[0].set_title("Ground truth (16 crop classes)")
    axes[1].imshow(np.ma.masked_where(~test_pixels, pred_map), cmap="nipy_spectral", vmin=1, vmax=16)
    axes[1].set_title("Hybrid model prediction\n(test area only)")
    axes[2].imshow(status, cmap=ListedColormap(["white", "lightgrey", "green", "red"]), vmin=0, vmax=3)
    axes[2].set_title("Test area: green = correct, red = wrong\n(grey = training area)")
    for ax in axes:
        ax.axis("off")

    OUT_PATH.parent.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    print("Saved:", OUT_PATH)