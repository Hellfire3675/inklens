"""Quantize weights, calibrate on validation data, then evaluate the shipped artifact."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from base64 import b64encode
import json
import numpy as np
from dataset import ROOT, load, pixels
from network import forward, softmax
from train import nll

WEB = ROOT / "web"


def pack(params):
    layers, restored = [], []
    for weight, bias in zip(params[::2], params[1::2]):
        scale = np.abs(weight).max(axis=0) / 127
        scale[scale == 0] = 1
        q = np.rint(weight / scale).astype('i1')
        layers.append(dict(inputs=len(weight), outputs=len(bias), scale=scale.tolist(),
                           bias=bias.tolist(), weights=b64encode(q.T.tobytes()).decode()))
        restored.extend([q * scale, bias])
    return layers, restored


def export():
    info = json.loads((ROOT / "data/training.json").read_text())
    with np.load(ROOT / "data/best.npz") as checkpoint:
        params = [checkpoint[f'arr_{i}'] for i in range(6)]
    layers, restored = pack(params)
    with load() as data:
        val = np.random.default_rng(info['seed']).permutation(60000)[55000:]
        logits = forward(pixels(data['x_train'][val]), restored)[-1]
        labels = data['y_train'][val]
        temp = min([i / 100 for i in range(50, 301)], key=lambda t: nll(logits / t, labels))
        model = dict(layers=layers, temperature=temp)
        WEB.mkdir(exist_ok=True)
        (WEB / 'model.json').write_text(json.dumps(model, separators=(',', ':')))
        test, y = data['x_test'], data['y_test']

    x = pixels(test)
    raw = forward(x, restored)[-1]
    probs = softmax(raw / temp)
    pred = probs.argmax(1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    stats = dict(correct=int((pred == y).sum()), count=len(y), temperature=temp,
                 parameters=sum(p.size for p in params), confusion=matrix.tolist(),
                 floatCorrect=int((forward(x, params)[-1].argmax(1) == y).sum()),
                 nllBefore=round(nll(raw, y), 6), nllAfter=round(nll(raw / temp, y), 6))
    # Preserve test order so the gallery does not cherry-pick unusual mistakes.
    errors = [dict(actual=int(y[i]), predicted=int(pred[i]), index=int(i),
                   pixels=b64encode(test[i].tobytes()).decode())
              for i in np.flatnonzero(pred != y)]
    print({k: v for k, v in stats.items() if k != 'confusion'})
    (WEB / 'results.json').write_text(json.dumps({**info, **stats, "errors": errors},
                                                 separators=(',', ':')))
    # Local-only fixture for checking every prediction in the JS runtime.
    (ROOT / 'data/test.bin').write_bytes(test.tobytes() + pred.astype('u1').tobytes())


if __name__ == '__main__':
    export()
