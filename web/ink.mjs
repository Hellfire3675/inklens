// Hand-drawn example paths in a 100 × 100 coordinate system.
export const examples = [
  'M55 15 C23 13 12 94 48 87 C79 81 82 12 55 15',
  'M29 36 Q43 27 55 15 Q53 56 48 87',
  'M24 33 C33 7 79 8 69 35 Q66 49 25 83 Q47 79 77 82',
  'M25 25 C37 13 79 7 67 29 Q62 39 44 47 C95 35 68 98 25 81',
  'M53 14 L21 60 L76 56 M63 30 L58 88',
  'M72 16 Q51 16 35 18 L28 48 C84 26 81 96 25 83',
  'M66 13 C38 21 10 82 45 86 C80 89 88 31 30 57',
  'M21 20 Q47 15 78 17 Q50 54 38 86',
  'M51 48 C0 19 81 1 69 26 C60 46 10 66 34 83 C55 99 96 67 51 48',
  'M71 26 C53 -8 6 54 37 56 Q53 60 72 28 Q68 57 43 88'
];

// Center by ink mass after fitting the longest side to 20 pixels.
export function normalize(alpha, width, height) {
  let l = width, t = height, r = -1, b = -1;
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const value = alpha[(width * y + x) * 4 + 3];
      if (value < 6) continue;
      l = Math.min(l, x); r = Math.max(r, x);
      t = Math.min(t, y); b = Math.max(b, y);
      mass += value; mx += value * (x + 0.5); my += value * (y + 0.5);
    }
  }
  if (!mass) return null;
  const scale = 20 / Math.max(r - l + 1, b - t + 1);
  const pixels = new Float32Array(784);
  const ox = 13.5 - mx / mass * scale, oy = 13.5 - my / mass * scale;
  // Splat each ink pixel into its four neighboring model pixels.
  for (let y = t; y <= b; y++) {
    for (let x = l; x <= r; x++) {
      const value = alpha[(width * y + x) * 4 + 3] / 255 * scale * scale;
      if (!value) continue;
      const sx = (x + 0.5) * scale + ox, sy = (y + 0.5) * scale + oy;
      const i = Math.floor(sx), j = Math.floor(sy);
      for (let v = j; v <= j + 1; v++) {
        for (let u = i; u <= i + 1; u++) {
          if (u >= 0 && u < 28 && v >= 0 && v < 28)
            pixels[v * 28 + u] += value * (1 - Math.abs(sx - u)) * (1 - Math.abs(sy - v));
        }
      }
    }
  }
  return pixels.map(x => Math.min(x, 1));
}
