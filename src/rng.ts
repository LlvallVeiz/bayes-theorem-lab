/**
 * Seeded PRNG (mulberry32) so every synthetic dataset in this lab is
 * reproducible bit-for-bit on any machine. No Math.random() anywhere:
 * a result you cannot re-run is a result you cannot check.
 */

/** mulberry32: tiny 32-bit seeded generator, returns uniforms in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function next(): number {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Standard normal sample via Box-Muller. Uses two uniforms; the second
 * variate of the pair is discarded for simplicity (data sizes here are
 * small, and a stateless function is easier to reason about).
 */
export function gaussian(rng: () => number, mean = 0, sd = 1): number {
  if (!(sd > 0)) throw new RangeError(`sd must be > 0, got ${sd}`);
  let u = 0;
  do {
    u = rng();
  } while (u === 0); // log(0) guard; probability ~2^-32, but cheap to exclude
  const v = rng();
  const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  return mean + sd * z;
}

/** Bernoulli(p) draw: 1 with probability p, else 0. */
export function bernoulli(rng: () => number, p: number): 0 | 1 {
  if (!(p >= 0 && p <= 1)) throw new RangeError(`p must be in [0, 1], got ${p}`);
  return rng() < p ? 1 : 0;
}
