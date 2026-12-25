[![InkLens, from handwritten strokes to a digit prediction](docs/overview.svg)](https://hellfire3675.github.io/inklens/)

# InkLens

**[Draw a digit](https://hellfire3675.github.io/inklens/) · [Explore all 149 errors](https://hellfire3675.github.io/inklens/#report) · [Model card](docs/MODEL_CARD.md)**

Draw a 7, then add a crossbar. How much does the prediction change? InkLens runs a small neural network in your browser and shows what happens between a pen stroke and a class score. The training code uses Python and NumPy. The browser runs the exported weights in plain JavaScript.

| Held-out MNIST accuracy | Model file | Trainable parameters | Python and JS agreement |
| --- | --- | --- | --- |
| 98.51% (9,851 / 10,000) | 151 KiB | 109,386 | 10,000 / 10,000 decisions |

## Try three experiments

1. **Change one stroke.** Draw with a mouse or finger, or select a sample with the keyboard. Compare the original drawing with the centered 28 × 28 input. Undo removes the last stroke.
2. **Hide some ink.** Open **Explain prediction** to inspect 49 occlusion experiments. Purple patches support the chosen class. Orange patches work against it.
3. **Find a failure.** In **Model report**, select row 7, column 2. Browse the ten test sevens classified as twos and compare their confidence scores.

The model has ten possible answers. It can confidently misread a doodle or unfamiliar handwriting. The score above measures performance on the official MNIST test images. It does not measure accuracy on visitors’ drawings.

## Run the demo locally

The trained model ships with the app. A static HTTP server is enough.

```sh
git clone https://github.com/Hellfire3675/inklens.git
cd inklens
python -m http.server 8000 --bind 127.0.0.1
```

Open [localhost:8000](http://127.0.0.1:8000/). Use HTTP so the browser can load the modules and JSON files. No account, API key or GPU is needed. InkLens keeps strokes in memory and sends no drawings to a server.

## Reproduce the model

Use Python 3.12 and Node.js 22 or newer. In a fresh Python virtual environment, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python ml/train.py
python ml/export.py
node tests/parity.mjs
```

The first run downloads the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and verifies its checksum. Training writes the best checkpoint into the ignored `data/` directory. Export replaces the model and report under `web/` and creates a local fixture for the full cross-runtime comparison. Floating-point differences between machines may change the resulting model slightly.

## Run the tests

```sh
python -m unittest discover -s tests -v
node --test tests/model.test.mjs
```

These tests run without downloading MNIST. They cover numerical gradients, optimizer behavior, image transformations, quantization, browser preprocessing, probabilities, heatmaps, control IDs and the complete error gallery.

## Project map

| File | What to look for |
| --- | --- |
| [ml/network.py](ml/network.py) | Dense layers, ReLU, backpropagation, Adam and bilinear image warps |
| [ml/train.py](ml/train.py) | Data split, learning rate schedule and checkpoint selection |
| [ml/export.py](ml/export.py) | Signed 8-bit weights, temperature fitting and evaluation |
| [web/ink.mjs](web/ink.mjs) | Drawing normalization and example strokes |
| [web/network.mjs](web/network.mjs) | Browser inference and occlusion |
| [web/report.mjs](web/report.mjs) | Interactive confusion matrix and gallery |

See the [model card](docs/MODEL_CARD.md) for evaluation details and [data credits](NOTICE.md) for MNIST attribution and licensing.
