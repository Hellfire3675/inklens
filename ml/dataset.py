"""Cache the public Keras MNIST archive outside version control."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load():
    path = ROOT / "data" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("MNIST download checksum mismatch")
        path.write_bytes(raw)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Corrupted cache: remove {path} and retry")
    return np.load(path, allow_pickle=False)


def pixels(images):
    return images.reshape(-1, 784).astype('f') / 255
