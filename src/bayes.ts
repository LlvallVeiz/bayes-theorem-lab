/**
 * Bayes' theorem for discrete hypotheses, plus the odds / log-odds form
 * that makes sequential updating a matter of addition.
 *
 *   P(H | E) = P(E | H) * P(H) / P(E),   P(E) = sum_H P(E | H) * P(H)
 *
 * In odds form the evidence term cancels:
 *
 *   posterior odds = prior odds * likelihood ratio
 *   log posterior odds = log prior odds + log likelihood ratio
 *
 * so each new independent piece of evidence just adds its log-LR.
 * That additivity is exactly why log-odds (logit) space is the natural
 * home for online / sequential Bayesian updating.
 */

export function assertProbability(p: number, name: string): void {
  if (!Number.isFinite(p) || p < 0 || p > 1) {
    throw new RangeError(`${name} must be a probability in [0, 1], got ${p}`);
  }
}

/**
 * Posterior over a finite set of mutually exclusive hypotheses.
 * `priors` need not be pre-normalized (they are normalized here), but
 * they must be non-negative with positive total mass; `likelihoods[i]`
 * is P(evidence | hypothesis i), each in [0, 1].
 */
export function posteriorDiscrete(priors: number[], likelihoods: number[]): number[] {
  if (priors.length === 0 || priors.length !== likelihoods.length) {
    throw new RangeError(
      `priors and likelihoods must have equal non-zero length, got ${priors.length} and ${likelihoods.length}`,
    );
  }
  let priorSum = 0;
  for (let i = 0; i < priors.length; i++) {
    const prior = priors[i]!;
    const lik = likelihoods[i]!;
    if (!Number.isFinite(prior) || prior < 0) {
      throw new RangeError(`priors[${i}] must be >= 0, got ${prior}`);
    }
    assertProbability(lik, `likelihoods[${i}]`);
    priorSum += prior;
  }
  if (priorSum <= 0) throw new RangeError("priors must have positive total mass");

  const unnormalized = priors.map((prior, i) => (prior / priorSum) * likelihoods[i]!);
  const evidence = unnormalized.reduce((s, x) => s + x, 0);
  if (evidence <= 0) {
    throw new RangeError("evidence has zero probability under every hypothesis");
  }
  return unnormalized.map((x) => x / evidence);
}

/** Binary Bayes: P(H | E) from P(H), P(E | H) and P(E | not H). */
export function bayesBinary(prior: number, likH: number, likNotH: number): number {
  assertProbability(prior, "prior");
  assertProbability(likH, "likH");
  assertProbability(likNotH, "likNotH");
  const numerator = likH * prior;
  const denominator = numerator + likNotH * (1 - prior);
  if (denominator <= 0) {
    throw new RangeError("evidence has zero probability under both H and not-H");
  }
  return numerator / denominator;
}

/** Odds = p / (1 - p). p must be strictly inside (0, 1). */
export function odds(p: number): number {
  if (!(p > 0 && p < 1)) throw new RangeError(`odds needs p in (0, 1), got ${p}`);
  return p / (1 - p);
}

/** Inverse of odds(): p = odds / (1 + odds). */
export function probFromOdds(o: number): number {
  if (!Number.isFinite(o) || o < 0) throw new RangeError(`odds must be >= 0, got ${o}`);
  return o / (1 + o);
}

/** Log-odds (logit): log(p / (1 - p)). p must be strictly inside (0, 1). */
export function logOdds(p: number): number {
  return Math.log(odds(p));
}

/** Inverse of logOdds() (the logistic sigmoid), numerically stable. */
export function probFromLogOdds(x: number): number {
  if (!Number.isFinite(x)) throw new RangeError(`log-odds must be finite, got ${x}`);
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

/**
 * Sequential updating in log-odds space: start from a prior probability
 * and add log(likelihood ratio) for each independent piece of evidence.
 * Returns the full trajectory, starting with the prior itself, so the
 * caller can see belief move step by step.
 *
 * A likelihood ratio of 1 is uninformative (no move); LR > 1 supports H,
 * LR < 1 supports not-H. Order does not matter for the final value
 * (addition commutes) — the tests verify that.
 */
export function sequentialLogOdds(prior: number, likelihoodRatios: number[]): number[] {
  let current = logOdds(prior); // also validates prior in (0, 1)
  const trajectory = [prior];
  for (let i = 0; i < likelihoodRatios.length; i++) {
    const lr = likelihoodRatios[i]!;
    if (!Number.isFinite(lr) || lr <= 0) {
      throw new RangeError(`likelihoodRatios[${i}] must be > 0, got ${lr}`);
    }
    current += Math.log(lr);
    trajectory.push(probFromLogOdds(current));
  }
  return trajectory;
}
