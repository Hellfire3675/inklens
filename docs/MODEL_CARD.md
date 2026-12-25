# InkLens model card

[Playground](https://hellfire3675.github.io/inklens/) · [Interactive report](https://hellfire3675.github.io/inklens/#report) · [Machine-readable results](../web/results.json)

## Purpose

InkLens estimates a single handwritten digit from 0 through 9. It is an educational demonstration of training, model compression and browser inference. It is unsuitable for reading documents, verifying identity or making consequential decisions.

## Training protocol

- **Data.** [Keras MNIST](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) contains 28 × 28 grayscale images. A NumPy permutation with seed 3675 assigns 55,000 training examples and 5,000 validation examples. The official 10,000-image test set stays separate.
- **Architecture.** Flattened input → 128 ReLU units → 64 ReLU units → 10 logits. Each dense layer has a bias. The network has 109,386 trainable scalars.
- **Optimization.** Mini-batches of 256, categorical cross-entropy, Adam with moment coefficients 0.9 and 0.999, and a cosine schedule from 0.002 to 0.00025 over 20 epochs. Half of each shuffled batch receives small bilinear warps that vary position, slant, angle and size.
- **Selection.** Epoch 16 minimized validation negative log likelihood at 0.05032. Its validation accuracy was 98.48%. Selection used the uncompressed network.
- **Export.** Divide each neuron's weights by its maximum absolute weight divided by 127 and round to signed bytes. Store a separate scale and floating-point bias per neuron. JavaScript reconstructs floating-point weights at load time. This reduces download size while keeping matrix arithmetic in floating point.
- **Calibration.** After quantization, choose the temperature that minimizes validation log loss over 0.50 through 3.00 in steps of 0.01. The selected temperature is 1.13. Softmax uses logits divided by this value. The predicted class is unchanged.

## Test results

| Model | Correct | Accuracy | Mean log loss |
| --- | ---: | ---: | ---: |
| Original checkpoint | 9,849 | 98.49% | — |
| Quantized weights | 9,851 | 98.51% | 0.045857 |
| Quantized weights with temperature scaling | 9,851 | 98.51% | 0.045778 |

Two additional correct predictions are a small difference on this particular test set. This run does not establish a general benefit from quantization. The full parity check matched all 10,000 top classes across NumPy and JavaScript. It checks decision agreement, not bitwise equality.

| Digit | Correct | Test images | Errors |
| --- | ---: | ---: | ---: |
| 0 | 971 | 980 | 9 |
| 1 | 1,131 | 1,135 | 4 |
| 2 | 1,015 | 1,032 | 17 |
| 3 | 994 | 1,010 | 16 |
| 4 | 966 | 982 | 16 |
| 5 | 876 | 892 | 16 |
| 6 | 944 | 958 | 14 |
| 7 | 1,010 | 1,028 | 18 |
| 8 | 955 | 974 | 19 |
| 9 | 989 | 1,009 | 20 |

The largest individual confusion was 7 → 2, with ten occurrences. In the [error explorer](https://hellfire3675.github.io/inklens/#report), rows correspond to labels and columns to predictions. The gallery includes all 149 errors in ascending zero-based dataset order.

## Input and explanations

MNIST pixels are divided by 255. For the drawing pad, the app reads ink opacity, fits the longest side of its bounding box to 20 pixels and aligns its center of mass to the center of a 28 × 28 grid. Each source pixel distributes ink to its four neighboring grid points.

The explanation masks one non-overlapping 4 × 4 patch per pass and measures the original winning logit minus the masked logit for that same class. Positive changes appear purple. Negative changes appear orange. The color scale is relative to the current drawing. Hidden-layer diagrams also scale each layer independently.

## Limitations

The test set does not evaluate the full touch or mouse input pipeline. Stroke width, handwriting style, position and incomplete digits can affect predictions. There is no rejection class for letters, symbols or multiple digits. Confidence is a model estimate and can be high on unsuitable input. Patch removal can create shapes outside the training distribution. Its effect depends on patch placement and interactions with other strokes.

See [NOTICE.md](../NOTICE.md) for data provenance and reuse terms.
