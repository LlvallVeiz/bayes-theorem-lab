/**
 * Gaussian naive Bayes from scratch — Bayes' theorem as a classifier.
 *
 *   P(y | x) ∝ P(y) * prod_j P(x_j | y)
 *
 * The "naive" assumption is that features are conditionally
 * independent given the class, which turns one hard joint density
 * into a product of easy 1-D Gaussians (mean/variance per class per
 * feature, estimated by counting). Everything is computed in log
 * space and normalized with log-sum-exp, so long feature vectors
 * cannot underflow to zero.
 *
 * Honest caveat, demonstrated in the demo: when the independence
 * assumption is wrong, the predicted probabilities tend to be
 * overconfident even when the argmax label is right. Accuracy and
 * calibration are different questions — see src/calibration.ts.
 */
import { gaussian, mulberry32 } from "./rng";

export interface GaussianNBModel {
  classes: number[];
  /** log P(y) per class. */
  logPriors: number[];
  /** means[classIndex][feature] */
  means: number[][];
  /** variances[classIndex][feature], floored at varSmoothing. */
  variances: number[][];
  nFeatures: number;
}

export function fitGaussianNB(
  X: number[][],
  y: number[],
  varSmoothing = 1e-9,
): GaussianNBModel {
  if (X.length === 0 || X.length !== y.length) {
    throw new RangeError(`X and y must have equal non-zero length, got ${X.length} and ${y.length}`);
  }
  const nFeatures = X[0]!.length;
  if (nFeatures === 0) throw new RangeError("X rows must have at least one feature");
  for (const row of X) {
    if (row.length !== nFeatures) throw new RangeError("all X rows must share one length");
    for (const v of row) if (!Number.isFinite(v)) throw new RangeError(`X must be finite, got ${v}`);
  }
  if (!(varSmoothing > 0)) throw new RangeError(`varSmoothing must be > 0, got ${varSmoothing}`);

  const classes = [...new Set(y)].sort((a, b) => a - b);
  const logPriors: number[] = [];
  const means: number[][] = [];
  const variances: number[][] = [];

  for (const c of classes) {
    const rows = X.filter((_, i) => y[i] === c);
    logPriors.push(Math.log(rows.length / X.length));
    const classMeans: number[] = [];
    const classVars: number[] = [];
    for (let j = 0; j < nFeatures; j++) {
      const mean = rows.reduce((s, r) => s + r[j]!, 0) / rows.length;
      // Population variance (divide by n): the MLE plug-in estimate.
      const variance =
        rows.reduce((s, r) => s + (r[j]! - mean) ** 2, 0) / rows.length;
      classMeans.push(mean);
      classVars.push(Math.max(variance, varSmoothing));
    }
    means.push(classMeans);
    variances.push(classVars);
  }
  return { classes, logPriors, means, variances, nFeatures };
}

/** Unnormalized log posterior per class: log P(y) + sum_j log N(x_j; mu_yj, var_yj). */
export function logPosterior(model: GaussianNBModel, x: number[]): number[] {
  if (x.length !== model.nFeatures) {
    throw new RangeError(`expected ${model.nFeatures} features, got ${x.length}`);
  }
  return model.classes.map((_, ci) => {
    let total = model.logPriors[ci]!;
    for (let j = 0; j < model.nFeatures; j++) {
      const variance = model.variances[ci]![j]!;
      const diff = x[j]! - model.means[ci]![j]!;
      total += -0.5 * (Math.log(2 * Math.PI * variance) + (diff * diff) / variance);
    }
    return total;
  });
}

/** Normalized P(y | x) per class, via log-sum-exp. Sums to 1. */
export function predictProba(model: GaussianNBModel, x: number[]): number[] {
  const logs = logPosterior(model, x);
  const max = Math.max(...logs);
  const exps = logs.map((l) => Math.exp(l - max));
  const sum = exps.reduce((s, v) => s + v, 0);
  return exps.map((v) => v / sum);
}

export function predict(model: GaussianNBModel, x: number[]): number {
  const logs = logPosterior(model, x);
  let best = 0;
  for (let i = 1; i < logs.length; i++) if (logs[i]! > logs[best]!) best = i;
  return model.classes[best]!;
}

export function accuracy(model: GaussianNBModel, X: number[][], y: number[]): number {
  if (X.length === 0 || X.length !== y.length) {
    throw new RangeError("X and y must have equal non-zero length");
  }
  let correct = 0;
  for (let i = 0; i < X.length; i++) if (predict(model, X[i]!) === y[i]) correct++;
  return correct / X.length;
}

/**
 * Seeded synthetic two-class data: class 0 ~ N([-1.5, -1], I),
 * class 1 ~ N([1.5, 1], I), balanced classes. The centers are
 * sqrt(3^2 + 2^2) ≈ 3.61 apart with unit variance, so the
 * Bayes-optimal accuracy is Phi(3.61/2) ≈ 96% — below 100% because
 * the clouds overlap. The tests check a range, not a magic number.
 */
export function generateSynthetic(
  seed: number,
  nPerClass: number,
): { X: number[][]; y: number[] } {
  if (!Number.isInteger(nPerClass) || nPerClass <= 0) {
    throw new RangeError(`nPerClass must be a positive integer, got ${nPerClass}`);
  }
  const rng = mulberry32(seed);
  const centers: Record<number, [number, number]> = {
    0: [-1.5, -1],
    1: [1.5, 1],
  };
  const X: number[][] = [];
  const y: number[] = [];
  for (const label of [0, 1]) {
    const [cx, cy] = centers[label]!;
    for (let i = 0; i < nPerClass; i++) {
      X.push([gaussian(rng, cx, 1), gaussian(rng, cy, 1)]);
      y.push(label);
    }
  }
  return { X, y };
}
