
"""Small conv-feature + MLP classifier, int8 quantisation and magnitude
pruning, all implemented from scratch in numpy.

Architecture: fixed 3x3 convolutional filter bank (edge/blob detectors,
im2col convolution) -> ReLU -> 2x2 max-pool -> flatten -> trained MLP
head (manual backprop + Adam). Keeping the conv bank fixed is a deliberate
edge-design choice: the trainable parameter count (and therefore the
quantisation/pruning surface) lives in the MLP head, exactly the part an
edge deployment would compress.

Compression:
  * int8 weight quantisation: per-tensor symmetric scale, weights stored
    as int8 and dequantised for inference (weight-only quantisation).
  * magnitude pruning: zero the smallest-|w| fraction of MLP weights.
Model size counts stored weight bytes (nonzero weights for pruned models,
plus a 4-byte index per nonzero -- a simple CSR-style estimate).
"""
from __future__ import annotations
import copy
import time
import numpy as np


MAX_BATCH = 100_000
MAX_DIM = 4_096


def _check_dim(value, name):
    if (not isinstance(value, int) or isinstance(value, bool)
            or not 1 <= value <= MAX_DIM):
        raise ValueError(f"{name} must be an integer in [1, {MAX_DIM}]")


def _finite_array(values, name):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be non-empty and finite")
    return arr


def conv2d_im2col(images: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """Valid 3x3 convolution. images (N,H,W), filters (F,3,3) -> (N,F,H-2,W-2)."""
    images = _finite_array(images, "images")
    filters = _finite_array(filters, "filters")
    if images.ndim != 3 or images.shape[0] > MAX_BATCH \
            or min(images.shape[1:]) < 3:
        raise ValueError("images must have shape (N, H, W) with H, W >= 3 "
                         f"and N <= {MAX_BATCH}")
    if filters.ndim != 3 or filters.shape[1:] != (3, 3) \
            or filters.shape[0] > MAX_DIM:
        raise ValueError("filters must have shape (F, 3, 3)")
    n, h, w = images.shape
    f = filters.shape[0]
    cols = np.stack([images[:, i:i + h - 2, j:j + w - 2]
                     for i in range(3) for j in range(3)], axis=-1)  # N,H-2,W-2,9
    out = cols @ filters.reshape(f, 9).T
    return np.transpose(out, (0, 3, 1, 2))


def maxpool2x2(x: np.ndarray) -> np.ndarray:
    x = _finite_array(x, "x")
    if x.ndim != 4 or x.shape[2] % 2 or x.shape[3] % 2:
        raise ValueError("x must have shape (N, F, even H, even W)")
    n, f, h, w = x.shape
    return x.reshape(n, f, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def default_filters() -> np.ndarray:
    """Hand-designed 3x3 edge/blob filter bank (8 filters)."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float) / 4
    sobel_y = sobel_x.T
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float) / 4
    diag1 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], float) / 4
    diag2 = np.fliplr(diag1)
    blur = np.ones((3, 3)) / 9
    sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float) / 4
    identity = np.zeros((3, 3)); identity[1, 1] = 1.0
    return np.stack([sobel_x, sobel_y, laplacian, diag1, diag2,
                     blur, sharpen, identity]).astype(np.float32)


class ConvMLPClassifier:
    def __init__(self, n_classes: int = 4, hidden: int = 64, seed: int = 8):
        _check_dim(n_classes, "n_classes")
        _check_dim(hidden, "hidden")
        self.n_classes = n_classes
        self.filters = default_filters()
        # 16x16 -> conv 14x14 -> pool 7x7, 8 filters => 392 features
        self.feature_dim = 8 * 7 * 7
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / self.feature_dim),
                             (self.feature_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden),
                             (hidden, n_classes)).astype(np.float32)
        self.b2 = np.zeros(n_classes, np.float32)

    def features(self, images: np.ndarray) -> np.ndarray:
        images = _finite_array(images, "images")
        if images.ndim != 3 or images.shape[1:] != (16, 16) \
                or images.shape[0] > MAX_BATCH:
            raise ValueError("images must have shape (N, 16, 16) with "
                             f"N <= {MAX_BATCH}")
        conv = np.maximum(conv2d_im2col(images, self.filters), 0)
        pooled = maxpool2x2(conv)
        return pooled.reshape(len(images), -1)

    def _forward(self, feats):
        h_pre = feats @ self.W1 + self.b1
        h = np.maximum(h_pre, 0)
        logits = h @ self.W2 + self.b2
        return h_pre, h, logits

    def predict(self, images: np.ndarray) -> np.ndarray:
        return np.argmax(self._forward(self.features(images))[2], axis=1)

    def accuracy(self, images, labels) -> float:
        return float(np.mean(self.predict(images) == labels))

    def fit(self, images, labels, epochs: int = 40, lr: float = 0.003,
            batch: int = 128, seed: int = 6, masks=None) -> list[float]:
        """Train the MLP head. `masks`=(mask_W1, mask_W2) freezes pruned
        weights at zero, enabling prune-then-fine-tune."""
        if (not isinstance(epochs, int) or isinstance(epochs, bool)
                or not 1 <= epochs <= 10_000):
            raise ValueError("epochs must be an integer in [1, 10000]")
        if (not isinstance(batch, int) or isinstance(batch, bool)
                or not 1 <= batch <= MAX_BATCH):
            raise ValueError(f"batch must be an integer in [1, {MAX_BATCH}]")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(images) or len(labels) == 0 \
                or not np.all(np.isfinite(labels.astype(float))) \
                or labels.min() < 0 or labels.max() >= self.n_classes \
                or not np.all(labels == labels.astype(int)):
            raise ValueError("labels must be integer class ids aligned "
                             "with images")
        labels = labels.astype(int)
        feats = self.features(images)
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, losses = 0, []
        for _ in range(epochs):
            order = rng.permutation(len(labels))
            epoch_loss = 0.0
            for s in range(0, len(labels), batch):
                idx = order[s:s + batch]
                xb, yb = feats[idx], labels[idx]
                h_pre, h, logits = self._forward(xb)
                logits = logits - logits.max(1, keepdims=True)
                probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
                epoch_loss += -np.log(probs[np.arange(len(yb)), yb] + 1e-12).sum()
                dlogits = probs.copy()
                dlogits[np.arange(len(yb)), yb] -= 1
                dlogits /= len(yb)
                dW2, db2 = h.T @ dlogits, dlogits.sum(0)
                dh = (dlogits @ self.W2.T) * (h_pre > 0)
                dW1, db1 = xb.T @ dh, dh.sum(0)
                step += 1
                for i, grad in enumerate([dW1, db1, dW2, db2]):
                    m[i] = 0.9 * m[i] + 0.1 * grad
                    v[i] = 0.999 * v[i] + 0.001 * grad ** 2
                    m_hat = m[i] / (1 - 0.9 ** step)
                    v_hat = v[i] / (1 - 0.999 ** step)
                    params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                if masks is not None:
                    params[0] *= masks[0]
                    params[2] *= masks[1]
                self.W1, self.b1, self.W2, self.b2 = params
            losses.append(epoch_loss / len(labels))
        return losses

    def weights(self):
        return [self.W1, self.W2]

    def clone(self):
        return copy.deepcopy(self)


def quantize_int8(w: np.ndarray):
    """Symmetric per-tensor int8 quantisation. Returns (int8 array, scale)."""
    w = _finite_array(w, "w")
    scale = float(np.max(np.abs(w))) / 127.0 if np.max(np.abs(w)) > 0 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return (np.asarray(q).astype(np.float32) * scale)


def apply_int8(model: ConvMLPClassifier) -> ConvMLPClassifier:
    out = model.clone()
    out.W1 = dequantize(*quantize_int8(out.W1))
    out.W2 = dequantize(*quantize_int8(out.W2))
    return out


def apply_pruning(model: ConvMLPClassifier, sparsity: float) -> ConvMLPClassifier:
    """Zero the smallest-magnitude `sparsity` fraction of each weight matrix."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    out = model.clone()
    for name in ("W1", "W2"):
        w = getattr(out, name)
        if sparsity == 0:
            continue
        threshold = np.quantile(np.abs(w), sparsity)
        w[np.abs(w) <= threshold] = 0.0
        setattr(out, name, w)
    return out


def model_size_bytes(model: ConvMLPClassifier, bytes_per_weight: int = 4,
                     sparse: bool = False) -> int:
    """Stored size: weights (+4-byte index per nonzero if sparse) + biases
    + fixed conv filters (fp32)."""
    _check_dim(bytes_per_weight, "bytes_per_weight")
    total = model.filters.size * 4 + (model.b1.size + model.b2.size) * 4
    for w in model.weights():
        if sparse:
            total += int(np.count_nonzero(w)) * (bytes_per_weight + 4)
        else:
            total += w.size * bytes_per_weight
    return int(total)


def measure_latency_ms(model: ConvMLPClassifier, images, repeats: int = 5) -> float:
    """Mean per-image inference latency, measured on this machine."""
    if (not isinstance(repeats, int) or isinstance(repeats, bool)
            or not 1 <= repeats <= 1_000):
        raise ValueError("repeats must be an integer in [1, 1000]")
    model.predict(images[:32])  # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(images)
    elapsed = time.perf_counter() - start
    return elapsed / (repeats * len(images)) * 1000


def prune_and_finetune(model: ConvMLPClassifier, sparsity: float,
                       images, labels, epochs: int = 15) -> ConvMLPClassifier:
    """Magnitude-prune, then fine-tune surviving weights with the pruned
    weights masked to zero -- the standard way to recover accuracy."""
    pruned = apply_pruning(model, sparsity)
    masks = ((pruned.W1 != 0).astype(np.float32),
             (pruned.W2 != 0).astype(np.float32))
    pruned.fit(images, labels, epochs=epochs, lr=0.0015, masks=masks)
    return pruned
