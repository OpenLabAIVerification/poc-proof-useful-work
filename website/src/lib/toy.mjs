// A toy of Pearl's noised product, small enough to draw. Same algebra as the pinned
// miner_base.noisy_gemm; smaller matrices, a plain 32-bit hash, and one hash per finished tile.
export const SIZE = 12;
export const RANK = 2;
export const TILE = 3;

const random = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};
const draw = (next, rows, cols) =>
  Array.from({ length: rows }, () => Array.from({ length: cols }, () => Math.floor(next() * 3) - 1));
export const mul = (x, y) => x.map((r) => y[0].map((_, j) => r.reduce((sum, v, p) => sum + v * y[p][j], 0)));
const zip = (x, y, f) => x.map((r, i) => r.map((v, j) => f(v, y[i][j])));
const add = (x, y) => zip(x, y, (a, b) => a + b);
const sub = (x, y) => zip(x, y, (a, b) => a - b);

// FNV-1a with a final mix. Pearl uses keyed BLAKE3.
const hash = (values, key) => {
  let h = 0x811c9dc5 ^ key;
  for (const v of values) h = Math.imul(h ^ (v & 0xffff), 0x01000193);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
};

const input = random(7);
export const A = draw(input, SIZE, SIZE);
export const B = draw(input, SIZE, SIZE);

/** One job: the inputs never change, the noise depends on the key. */
export function job(key) {
  const next = random(key * 7919);
  const [EAL, EAR] = [draw(next, SIZE, RANK), draw(next, RANK, SIZE)];
  const [EBL, EBR] = [draw(next, SIZE, RANK), draw(next, RANK, SIZE)];
  const noiseA = mul(EAL, EAR);
  const noiseB = mul(EBL, EBR);
  const noisedA = add(A, noiseA);
  const noisedB = add(B, noiseB);
  const noised = mul(noisedA, noisedB);
  const clean = sub(sub(noised, mul(mul(A, EBL), EBR)), mul(EAL, mul(EAR, noisedB)));
  const tiles = [];
  for (let i = 0; i < SIZE; i += TILE)
    for (let j = 0; j < SIZE; j += TILE)
      tiles.push({ i, j, hash: hash(noised.slice(i, i + TILE).flatMap((r) => r.slice(j, j + TILE)), key) });
  return { noiseA, noiseB, noisedA, noisedB, noised, clean, tiles };
}
/** A tile wins when its hash, read as a number from 0 to 1, is below the target. */
export const wins = (tile, target) => tile.hash / 2 ** 32 < target;

/** One matrix as SVG squares: the stronger, the larger. */
export const squares = (matrix) => {
  const all = matrix.flat();
  const [low, high] = [Math.min(...all), Math.max(...all)];
  return matrix
    .flatMap((r, i) =>
      r.map((v, j) => {
        const level = high === low ? 0.5 : (v - low) / (high - low);
        return `<rect x="${j + 0.06}" y="${i + 0.06}" width=".88" height=".88" rx=".16" fill-opacity="${(0.07 + 0.9 * level).toFixed(2)}"/>`;
      }),
    )
    .join("");
};
