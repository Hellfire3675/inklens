import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createNetwork, decode } from '../web/network.mjs';
import { normalize } from '../web/ink.mjs';

const read = name => JSON.parse(readFileSync(new URL('../web/' + name + '.json', import.meta.url)));
const model = read('model');
const result = read('results');
const net = createNetwork(model);
test('controls and SVG symbols have unique IDs and all icons resolve', () => {
  const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, icon] of page.matchAll(/<use href="#([^"]+)"/g)) assert.ok(ids.includes(icon));
});
const x = Float32Array.from(decode(result.errors[0].pixels), v => v / 255);

test('invalid inputs and model shapes are rejected', () => {
  assert.throws(() => net.forward([1]), RangeError);
  assert.throws(() => createNetwork({ ...model, temperature: 0 }));
  assert.throws(() => createNetwork({ ...model, layers: model.layers.slice(1) }));
});
test('probabilities are finite and normalized, ReLU activations are nonnegative', () => {
  for (const v of [x, new Float32Array(784), new Float32Array(784).fill(1)]) {
    const { scores, digit, activations } = net.forward(v, true);
    assert.ok(Math.abs(scores.reduce((a,b) => a + b) - 1) < 1e-6);
    assert.equal(scores[digit], Math.max(...scores));
    assert.deepEqual(activations.map(a => a.length), [128, 64, 10]);
    assert.ok(activations.slice(0, 2).every(a => a.every(n => n >= 0)));
  }
});
test('the report reconciles every error with its matrix cell and the shipped weights', () => {
  const matrix = Array.from({ length: 10 }, () => Array(10).fill(0));
  let previous = -1;
  for (const error of result.errors) {
    const input = Float32Array.from(decode(error.pixels), v => v / 255);
    assert.ok(error.index > previous && error.index < result.count);
    previous = error.index;
    assert.equal(net.forward(input).digit, error.predicted);
    assert.notEqual(error.actual, error.predicted);
    matrix[error.actual][error.predicted]++;
  }
  matrix.forEach((row, i) => row[i] = result.confusion[i][i]);
  assert.deepEqual(matrix, result.confusion);
  assert.equal(matrix.flat().reduce((a,b) => a+b), 10000);
  assert.equal(result.correct + result.errors.length, result.count);
  assert.ok(result.correct / result.count > 0.98);
});
test('the chosen checkpoint has minimum validation loss', () => {
  const best = Math.min(...result.history.map(h => h.nll));
  assert.equal(result.history[result.selectedEpoch - 1].nll, best);
});
test('occlusion leaves the original intact and ignores empty patches', () => {
  const original = x.slice();
  const changes = net.occlusion(x, net.forward(x).digit);
  assert.equal(changes.length, 49);
  assert.ok(changes.every(Number.isFinite));
  assert.ok(changes.some(v => v !== 0));
  assert.ok(net.occlusion(new Float32Array(784), 1).every(v => v === 0));
  assert.deepEqual(original, x);
});
test('blank canvas produces no prediction', () => {
  assert.equal(normalize(new Uint8Array(400), 10, 10), null);
});
test('centering is invariant to translation on the pad', () => {
  function stroke(dx) {
    const image = new Uint8Array(80 * 80 * 4);
    for (let y = 10; y < 70; y++) {
      for (let x = dx; x < dx + 9; x++) image[4 * (y * 80 + x) + 3] = 255;
    }
    return normalize(image, 80, 80);
  }
  assert.deepEqual(stroke(0), stroke(60));
  assert.equal(net.forward(stroke(0)).digit, 1);
});
