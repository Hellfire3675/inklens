// Each row in the file describes one output neuron, encoded as signed bytes.
export function decode(text) {
  return Uint8Array.from(atob(text), c => c.charCodeAt(0));
}

export function createNetwork(model) {
  if (!(model.temperature > 0)) throw new Error('Invalid temperature');
  let size = 784;
  const layers = model.layers.map(({ inputs, outputs, weights, scale, bias }) => {
    const bytes = new Int8Array(decode(weights).buffer);
    if (inputs !== size || bytes.length !== inputs * outputs ||
        scale.length !== outputs || bias.length !== outputs) throw new Error('Invalid layer');
    size = outputs;
    return { inputs, outputs, bias, w: Float32Array.from(bytes, (v, i) =>
      v * scale[Math.floor(i / inputs)]) };
  });
  if (size !== 10) throw new Error('Expected ten digits');

  function forward(pixels, capture = false) {
    if (pixels.length !== 784) throw new RangeError('Expected 28 × 28 pixels');
    let x = pixels;
    const activations = [];
    for (const layer of layers) {
      const { inputs, outputs, bias, w } = layer;
      const z = new Float32Array(outputs);
      for (let j = 0, k = 0; j < outputs; j++) {
        let v = bias[j];
        for (let i = 0; i < inputs; i++) v += x[i] * w[k++];
        z[j] = layer === layers.at(-1) ? v : Math.max(0, v);
      }
      if (capture) activations.push(z);
      x = z;
    }
    const peak = Math.max(...x);
    const exp = Array.from(x, v => Math.exp((v - peak) / model.temperature));
    const sum = exp.reduce((a, b) => a + b);
    return { scores: exp.map(v => v / sum), activations, digit: x.indexOf(peak) };
  }

  // Signed change in the chosen logit when one 4 × 4 patch is erased.
  function occlusion(pixels, digit) {
    const baseline = forward(pixels, true).activations.at(-1)[digit];
    const changes = [];
    for (let y = 0; y < 28; y += 4) {
      for (let x = 0; x < 28; x += 4) {
        const probe = pixels.slice();
        for (let i = y; i < y + 4; i++) probe.fill(0, 28 * i + x, 28 * i + x + 4);
        changes.push(baseline - forward(probe, true).activations.at(-1)[digit]);
      }
    }
    return changes;
  }
  return { forward, occlusion };
}
