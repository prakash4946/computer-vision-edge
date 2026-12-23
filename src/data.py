
"""Synthetic 16x16 grayscale shape images (circle/square/triangle/cross).

Each image draws one shape at a random position and size with random
intensity, adds Gaussian noise and occasional occlusion bars, so the
classifier must learn shape rather than memorise pixels. All data are
simulated -- this is a stand-in for a small edge-camera classification
task, not a real vision benchmark.
"""
from __future__ import annotations
import numpy as np

CLASSES = ["circle", "square", "triangle", "cross"]
SIZE = 16


def draw_shape(label: int, rng: np.random.Generator) -> np.ndarray:
    if label not in range(len(CLASSES)):
        raise ValueError(f"label must be in [0, {len(CLASSES)})")
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    cx, cy = rng.uniform(5, 11, size=2)
    r = rng.uniform(3.0, 5.5)
    if label == 0:      # circle
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    elif label == 1:    # square
        mask = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
    elif label == 2:    # triangle (apex up)
        mask = (yy >= cy - r) & (yy <= cy + r) & \
               (np.abs(xx - cx) <= (yy - (cy - r)) * 0.55)
    else:               # cross / plus
        mask = ((np.abs(xx - cx) <= r * 0.35) & (np.abs(yy - cy) <= r)) | \
               ((np.abs(yy - cy) <= r * 0.35) & (np.abs(xx - cx) <= r))
    img = np.where(mask, rng.uniform(0.65, 1.0), rng.uniform(0.0, 0.15))
    img = img + rng.normal(0, 0.08, img.shape)
    if rng.random() < 0.25:  # occlusion bar
        row = int(rng.integers(0, SIZE))
        img[row:row + 2, :] = rng.uniform(0, 0.2)
    return np.clip(img, 0, 1).astype(np.float32)


def make_dataset(n_per_class: int = 600, seed: int = 21):
    if (not isinstance(n_per_class, int) or isinstance(n_per_class, bool)
            or not 1 <= n_per_class <= 100_000):
        raise ValueError("n_per_class must be an integer in [1, 100000]")
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(len(CLASSES)):
        for _ in range(n_per_class):
            X.append(draw_shape(label, rng))
            y.append(label)
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))
    return X[order], y[order]


def train_test_split(X, y, test_fraction: float = 0.25, seed: int = 4):
    if len(X) != len(y) or len(y) < 2:
        raise ValueError("X and y must be aligned with at least 2 rows")
    if not np.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_fraction)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], y[train], X[test], y[test]
