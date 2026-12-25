"""Train and select on the training split only. The test set stays sealed."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import numpy as np
from dataset import ROOT, load, pixels
from network import initialize, Adam, gradients, augment, forward, softmax

SEED = 3675
EPOCHS = 20
BATCH = 256


def nll(logits, y):
    probs = softmax(logits.astype(float))
    return -np.log(probs[np.arange(len(y)), y].clip(1e-15)).mean()


def fit():
    rng = np.random.default_rng(SEED)
    with load() as data:
        order = rng.permutation(60000)
        x = pixels(data['x_train'][order])
        y = data['y_train'][order]
    train, val = x[:55000], x[55000:]
    labels = y[55000:]
    params = initialize(rng)
    optimizer = Adam(params)
    history = []
    best = float('inf')
    for epoch in range(EPOCHS):
        rate = float(0.00025 + 0.00175 * (1 + np.cos(np.pi * epoch / (EPOCHS - 1))) / 2)
        indices = rng.permutation(len(train))
        for start in range(0, len(train), BATCH):
            ix = indices[start:start + BATCH]
            batch = augment(train[ix], rng)
            optimizer.step(gradients(batch, y[ix], params), rate)
        scores = forward(val, params)[-1]
        loss = nll(scores, labels)
        acc = float((scores.argmax(1) == labels).mean())
        history.append(dict(epoch=epoch + 1, validationAccuracy=acc, nll=round(loss, 6)))
        print(epoch + 1, f"validation {acc:.2%} loss {loss:.5f}", flush=True)
        if loss < best:
            best = loss
            selected = epoch + 1
            np.savez(ROOT / 'data' / 'best.npz', *params)
    info = dict(seed=SEED, history=history, selectedEpoch=selected)
    (ROOT / 'data' / 'training.json').write_text(json.dumps(info))


if __name__ == '__main__':
    fit()
