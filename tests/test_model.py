
import unittest
import numpy as np

from src.data import make_dataset
from src.model import (ConvMLPClassifier, apply_int8, apply_pruning,
                       conv2d_im2col, dequantize, model_size_bytes,
                       quantize_int8)


class TestConv(unittest.TestCase):
    def test_output_shape(self):
        images = np.random.default_rng(0).random((5, 16, 16)).astype(np.float32)
        out = conv2d_im2col(images, np.ones((8, 3, 3), np.float32))
        self.assertEqual(out.shape, (5, 8, 14, 14))

    def test_identity_filter_recovers_centre(self):
        img = np.arange(25, dtype=np.float32).reshape(1, 5, 5)
        filt = np.zeros((1, 3, 3), np.float32); filt[0, 1, 1] = 1
        out = conv2d_im2col(img, filt)
        np.testing.assert_array_equal(out[0, 0], img[0, 1:-1, 1:-1])


class TestCompression(unittest.TestCase):
    def test_int8_roundtrip_error_bounded(self):
        rng = np.random.default_rng(1)
        w = rng.normal(0, 0.5, (50, 50)).astype(np.float32)
        q, scale = quantize_int8(w)
        self.assertEqual(q.dtype, np.int8)
        self.assertLess(np.max(np.abs(dequantize(q, scale) - w)), scale)

    def test_pruning_sparsity_and_size(self):
        model = ConvMLPClassifier()
        pruned = apply_pruning(model, 0.75)
        frac_zero = np.mean(pruned.W1 == 0)
        self.assertGreater(frac_zero, 0.7)
        self.assertLess(model_size_bytes(pruned, 4, sparse=True),
                        model_size_bytes(model, 4, sparse=False))
        self.assertLess(model_size_bytes(apply_int8(model), 1, sparse=False),
                        model_size_bytes(model, 4, sparse=False) / 3)


class TestTraining(unittest.TestCase):
    def test_learns_shapes(self):
        X, y = make_dataset(n_per_class=150, seed=3)
        model = ConvMLPClassifier(hidden=32)
        losses = model.fit(X, y, epochs=25)
        self.assertLess(losses[-1], losses[0])
        self.assertGreater(model.accuracy(X, y), 0.85)


if __name__ == "__main__":
    unittest.main()
