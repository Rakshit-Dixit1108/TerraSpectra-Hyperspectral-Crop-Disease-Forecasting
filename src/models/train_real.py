"""Train the 3D-CNN and the hybrid model on real Indian Pines data (16 classes)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from cnn3d import Small3DCNN
from hybrid import HybridCNNViT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
PATCH = 9
BLOCK = 29      # 145 / 29 = 5 blocks per side, 25 blocks in total
EPOCHS = 15
N_CLASSES = 16


def make_patches(cube, coords):
    half = PATCH // 2
    padded = np.pad(cube, ((half, half), (half, half), (0, 0)), mode="reflect")
    patches = [
        padded[i:i + PATCH, j:j + PATCH, :].transpose(2, 0, 1) for i, j in coords
    ]
    x = np.array(patches, dtype=np.float32)[:, None]
    return torch.from_numpy(x)


def train_and_eval(model, x, y, train_idx, test_idx):
    counts = torch.bincount(y[train_idx], minlength=N_CLASSES).clamp(min=1).float()
    weights = counts.sum() / (N_CLASSES * counts)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        total = 0.0
        for k in range(0, len(order), 64):
            batch = order[k:k + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}: loss {total / len(order):.4f}")

    model.eval()
    with torch.no_grad():
        pred = torch.cat([
            model(x[test_idx[k:k + 256]]).argmax(1)
            for k in range(0, len(test_idx), 256)
        ])
    truth = y[test_idx]
    accuracy = (pred == truth).float().mean().item()
    f1 = f1_score(truth.numpy(), pred.numpy(), average="macro",
                  labels=np.unique(truth.numpy()), zero_division=0)
    return accuracy, f1


if __name__ == "__main__":
    cube = np.load(DATA_DIR / "indian_pines_pca.npy")
    labels = np.load(DATA_DIR / "indian_pines_labels.npy")
    cube = (cube - cube.mean(axis=(0, 1))) / (cube.std(axis=(0, 1)) + 1e-8)

    # Labelled pixels only (0 = unlabelled)
    ys, xs = np.nonzero(labels)
    coords = list(zip(ys.tolist(), xs.tolist()))
    y = torch.tensor(labels[ys, xs] - 1, dtype=torch.long)  # classes 0..15

    # Spatial split: whole blocks go to train or to test
    blocks_per_side = int(np.ceil(cube.shape[0] / BLOCK))
    block_id = np.array([(i // BLOCK) * blocks_per_side + (j // BLOCK) for i, j in coords])
    rng = np.random.default_rng(42)
    train_blocks = rng.permutation(blocks_per_side ** 2)[: int(0.7 * blocks_per_side ** 2)]
    is_train = np.isin(block_id, train_blocks)
    train_idx = torch.from_numpy(np.nonzero(is_train)[0])
    test_idx = torch.from_numpy(np.nonzero(~is_train)[0])
    print("Train pixels:", len(train_idx), "| Test pixels:", len(test_idx))
    print("Classes in test set:", len(torch.unique(y[test_idx])), "of", N_CLASSES)

    x = make_patches(cube, coords)

    results = {}
    for name, build in [
        ("3D-CNN", lambda: Small3DCNN(n_classes=N_CLASSES)),
        ("Hybrid CNN+Transformer", lambda: HybridCNNViT(n_bands=10, n_classes=N_CLASSES)),
    ]:
        print(name)
        torch.manual_seed(0)
        model = build()
        results[name] = train_and_eval(model, x, y, train_idx, test_idx)
        if name.startswith("Hybrid"):
            (PROJECT_ROOT / "models").mkdir(exist_ok=True)
            torch.save(model.state_dict(), PROJECT_ROOT / "models" / "hybrid_indian_pines.pt")

    print("\nResults on real data (spatial split)")
    for name, (acc, f1) in results.items():
        print(f"{name}: accuracy {acc:.3f}, macro F1 {f1:.3f}")