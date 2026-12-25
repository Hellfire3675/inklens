import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml'))
from network import Adam, augment, gradients, initialize, forward
from train import nll
from export import pack


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x = self.rng.random((6, 5))
        self.y = np.array([0, 1, 0, 1, 1, 0])
        self.params = [a.astype(float) for a in initialize(self.rng, (5, 4, 3, 2))]

    def loss(self):
        return nll(forward(self.x, self.params)[-1], self.y)

    def test_backprop_matches_finite_differences(self):
        eps = 1e-6
        grads = gradients(self.x, self.y, self.params)
        for p, grad in zip(self.params, grads):
            for i in np.ndindex(p.shape):
                saved = p[i]
                p[i] = saved + eps
                plus = self.loss()
                p[i] = saved - eps
                minus = self.loss()
                p[i] = saved
                self.assertAlmostEqual(grad[i], (plus - minus) / (2 * eps), places=6)

    def test_optimizer_reduces_loss(self):
        before = self.loss()
        optimizer = Adam(self.params)
        for _ in range(10):
            optimizer.step(gradients(self.x, self.y, self.params), 0.01)
        self.assertLess(self.loss(), before)

    def test_augmentation_is_seeded_and_preserves_half_batch(self):
        x = self.rng.random((12, 784), dtype=np.float32)
        a = augment(x.copy(), np.random.default_rng(19))
        b = augment(x.copy(), np.random.default_rng(19))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[6:], x[6:])
        self.assertFalse(np.allclose(a[:6], x[:6]))
        self.assertTrue(a.min() >= 0 and a.max() <= 1)

    def test_quantization_error_bound_and_zero_channel(self):
        self.params[0][:, 0] = 0
        layers, restored = pack(self.params)
        for i, layer in enumerate(layers):
            error = np.abs(self.params[i * 2] - restored[i * 2])
            self.assertTrue((error <= np.array(layer['scale']) / 2 + 1e-7).all())
            np.testing.assert_array_equal(self.params[i * 2 + 1], restored[i * 2 + 1])


if __name__ == '__main__':
    unittest.main()
