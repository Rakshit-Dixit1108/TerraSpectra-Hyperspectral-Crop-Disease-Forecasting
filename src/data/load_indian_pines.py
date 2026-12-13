"""Load the real Indian Pines scene, reduce its bands with PCA and save it."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
N_COMPONENTS = 10


def load_scene():
    """Return the cube (H, W, bands) and the label map (H, W). 0 = unlabelled."""
    cube = loadmat(RAW_DIR / "Indian_pines_corrected.mat")["indian_pines_corrected"]
    labels = loadmat(RAW_DIR / "Indian_pines_gt.mat")["indian_pines_gt"]
    return cube.astype(np.float32), labels.astype(np.int64)


if __name__ == "__main__":
    cube, labels = load_scene()
    print("Cube shape:", cube.shape)
    print("Label map shape:", labels.shape)
    print("Labelled pixels:", int((labels > 0).sum()), "of", labels.size)

    classes, counts = np.unique(labels[labels > 0], return_counts=True)
    for c, n in zip(classes, counts):
        print(f"  class {c}: {n} pixels")

    h, w, b = cube.shape
    pixels = cube.reshape(-1, b)
    pixels = (pixels - pixels.mean(axis=0)) / (pixels.std(axis=0) + 1e-8)
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    reduced = pca.fit_transform(pixels).reshape(h, w, N_COMPONENTS)
    print("Reduced shape:", reduced.shape)
    print("Variance kept:", round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "indian_pines_pca.npy", reduced.astype(np.float32))
    np.save(OUT_DIR / "indian_pines_labels.npy", labels)