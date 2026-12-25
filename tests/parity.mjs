// Run after ml/export.py. Compares all test decisions with the NumPy implementation.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { createNetwork } from '../web/network.mjs';

const buffer = readFileSync('data/test.bin');
assert.equal(buffer.length, 785 * 10000);
const network = createNetwork(JSON.parse(readFileSync('web/model.json')));
for (let i = 0; i < 10000; i++) {
  const x = Float32Array.from(buffer.subarray(i * 784, i * 784 + 784), v => v / 255);
  assert.equal(network.forward(x).digit, buffer[7840000 + i], 'Disagreement at ' + i);
}
console.log('10,000/10,000 predictions agree with NumPy.');
