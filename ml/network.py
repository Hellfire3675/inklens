"""Small dense network, optimized with mini-batch Adam."""
import numpy as np


def initialize(rng, widths=(784, 128, 64, 10)):
    params = []
    for inputs, outputs in zip(widths, widths[1:]):
        w = rng.standard_normal((inputs, outputs), dtype=np.float32)
        params.extend([w * np.float32((2 / inputs) ** 0.5), np.zeros(outputs, np.float32)])
    return params


def forward(x, params):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h1, h2, h2 @ w3 + b3


def softmax(logits):
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def gradients(x, y, params):
    h1, h2, logits = forward(x, params)
    dz = softmax(logits)
    dz[np.arange(len(y)), y] -= 1
    dz /= len(y)
    d2 = (dz @ params[4].T) * (h2 > 0)
    d1 = (d2 @ params[2].T) * (h1 > 0)
    return [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ dz, dz.sum(0)]


class Adam:
    def __init__(self, params):
        self.params = params
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads, rate):
        self.t += 1
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= rate * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def augment(x, rng):
    """Warp half of a batch using bilinear sampling around the image center."""
    n = len(x) // 2
    images = x[:n].reshape(n, 28, 28)
    y, u = np.indices((28, 28), dtype=np.float32) - 13.5
    shift_x, shift_y, angle, shear, scale = rng.uniform(-1, 1, (5, n, 1, 1)).astype('f')
    sx = 13.5 + u * (1 + scale * 0.1) + y * (angle * 0.18 + shear * 0.13) + shift_x
    sy = 13.5 + y * (1 + scale * 0.1) - u * angle * 0.18 + shift_y
    sx, sy = sx.clip(0, 26.999), sy.clip(0, 26.999)
    i, j = sx.astype(np.int32), sy.astype(np.int32)
    a, b = sx - i.astype('f'), sy - j.astype('f')
    k = np.arange(n)[:, None, None]
    top = images[k, j, i] * (1 - a) + images[k, j, i + 1] * a
    bottom = images[k, j + 1, i] * (1 - a) + images[k, j + 1, i + 1] * a
    x[:n] = (top * (1 - b) + bottom * b).reshape(n, 784)
    return x
