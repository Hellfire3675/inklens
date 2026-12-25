# Data and attribution

InkLens uses MNIST handwritten digits, copyright Yann LeCun and Corinna Cortes, derived from the NIST datasets. The [Keras dataset source](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) provides the archive location, checksum, attribution and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) terms.

The test gallery in `web/results.json` contains the 149 misclassified images in their original order, with zero-based indices, labels and added predictions. Pixel values are stored as base64 bytes and rendered in purple. The full archive stays local. The weights in `web/model.json` were learned from MNIST and quantized. Both exported JSON files are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). No endorsement by the dataset authors is implied.

The drawing pad examples are original vector strokes, separate from the MNIST test gallery.
