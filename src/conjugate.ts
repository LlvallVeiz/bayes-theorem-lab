/**
 * Conjugate priors: prior families closed under Bayesian updating, so
 * the posterior stays in the same family and learning is bookkeeping
 * on a few parameters instead of numerical integration.
 *
 * 1. Beta-Binomial:  theta ~ Beta(alpha, beta), successes ~ Binomial.
 *    Posterior is Beta(alpha + successes, beta + failures).
 *    alpha/beta read as pseudo-counts of prior successes/failures.
 *
 * 2. Normal-Normal (known observation variance sigma^2):
 *    mu ~ Normal(m0, v0), observations x_i ~ Normal(mu, sigma^2).
 *    Precisions add: 1/v_post = 1/v0 + n/sigma^2, and the posterior
 *    mean is the precision-weighted blend of prior mean and sample mean.
 *
 * References: Bishop, PRML ch. 2; Murphy, PML ch. 4 (docs/RESEARCH.md).
 */

export interface BetaParams {
  alpha: number;
  beta: number;
}

export interface NormalParams {
  mean: number;
  variance: number;
}

function assertBeta(p: BetaParams, name: string): void {
  if (!(p.alpha > 0) || !(p.beta > 0)) {
    throw new RangeError(`${name} needs alpha, beta > 0, got (${p.alpha}, ${p.beta})`);
  }
}

function assertCount(n: number, name: string): void {
  if (!Number.isInteger(n) || n < 0) {
    throw new RangeError(`${name} must be a non-negative integer, got ${n}`);
  }
}

/** Beta-Binomial posterior: add observed successes/failures to the pseudo-counts. */
export function betaPosterior(prior: BetaParams, successes: number, failures: number): BetaParams {
  assertBeta(prior, "prior");
  assertCount(successes, "successes");
  assertCount(failures, "failures");
  return { alpha: prior.alpha + successes, beta: prior.beta + failures };
}

/** E[theta] for Beta(alpha, beta). */
export function betaMean(p: BetaParams): number {
  assertBeta(p, "beta params");
  return p.alpha / (p.alpha + p.beta);
}

/** Var[theta] for Beta(alpha, beta): shrinks as pseudo-counts grow. */
export function betaVariance(p: BetaParams): number {
  assertBeta(p, "beta params");
  const s = p.alpha + p.beta;
  return (p.alpha * p.beta) / (s * s * (s + 1));
}

/**
 * Posterior mode (MAP estimate). Only interior when alpha, beta > 1;
 * otherwise the density peaks at a boundary and we return null rather
 * than pretend a boundary value is a mode estimate.
 */
export function betaMode(p: BetaParams): number | null {
  assertBeta(p, "beta params");
  if (p.alpha <= 1 || p.beta <= 1) return null;
  return (p.alpha - 1) / (p.alpha + p.beta - 2);
}

/**
 * Posterior predictive P(next trial succeeds | data) for the
 * Beta-Binomial model. Integrating theta out gives exactly the
 * posterior mean alpha/(alpha+beta) — Laplace's rule of succession
 * is the special case alpha = beta = 1.
 */
export function betaPredictive(posterior: BetaParams): number {
  return betaMean(posterior);
}

/** Lanczos approximation of log Gamma(x) for x > 0 (g = 7, 9 coefficients). */
export function logGamma(x: number): number {
  if (!(x > 0)) throw new RangeError(`logGamma needs x > 0, got ${x}`);
  const coeff = [
    0.9999999999998099, 676.5203681218851, -1259.1392167224028,
    771.3234287776531, -176.6150291621406, 12.507343278686905,
    -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) {
    // Reflection: Gamma(x) * Gamma(1 - x) = pi / sin(pi x)
    return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  }
  const z = x - 1;
  let acc = coeff[0]!;
  for (let i = 1; i < coeff.length; i++) acc += coeff[i]! / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(acc);
}

/** Beta(alpha, beta) density at theta in (0, 1), computed in log space. */
export function betaPdf(theta: number, p: BetaParams): number {
  assertBeta(p, "beta params");
  if (!(theta > 0 && theta < 1)) {
    throw new RangeError(`betaPdf needs theta in (0, 1), got ${theta}`);
  }
  const logNorm = logGamma(p.alpha + p.beta) - logGamma(p.alpha) - logGamma(p.beta);
  return Math.exp(
    logNorm + (p.alpha - 1) * Math.log(theta) + (p.beta - 1) * Math.log(1 - theta),
  );
}

/**
 * Normal-Normal posterior with known observation variance.
 * `data` may be empty (posterior = prior). Precision = 1/variance;
 * precisions add, means blend with precision weights.
 */
export function normalPosterior(
  prior: NormalParams,
  data: number[],
  observationVariance: number,
): NormalParams {
  if (!Number.isFinite(prior.mean) || !(prior.variance > 0)) {
    throw new RangeError(`prior needs finite mean and variance > 0, got (${prior.mean}, ${prior.variance})`);
  }
  if (!(observationVariance > 0)) {
    throw new RangeError(`observationVariance must be > 0, got ${observationVariance}`);
  }
  for (const x of data) {
    if (!Number.isFinite(x)) throw new RangeError(`data must be finite, got ${x}`);
  }
  const priorPrecision = 1 / prior.variance;
  const dataPrecision = data.length / observationVariance;
  const posteriorPrecision = priorPrecision + dataPrecision;
  const sampleSum = data.reduce((s, x) => s + x, 0);
  const mean =
    (priorPrecision * prior.mean + sampleSum / observationVariance) / posteriorPrecision;
  return { mean, variance: 1 / posteriorPrecision };
}

/**
 * Posterior predictive for the next observation: Normal with the
 * posterior mean and variance = posterior variance + observation
 * variance (uncertainty about mu plus noise in the new draw).
 */
export function normalPredictive(
  posterior: NormalParams,
  observationVariance: number,
): NormalParams {
  if (!(posterior.variance > 0) || !(observationVariance > 0)) {
    throw new RangeError("variances must be > 0");
  }
  return { mean: posterior.mean, variance: posterior.variance + observationVariance };
}
