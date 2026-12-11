// Hand-computed checks for the Beta-Binomial and Normal-Normal
// conjugate updates.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  betaMean,
  betaMode,
  betaPdf,
  betaPosterior,
  betaPredictive,
  betaVariance,
  logGamma,
  normalPosterior,
  normalPredictive,
} from "../dist/index.js";

const close = (a, b, eps = 1e-12) =>
  assert.ok(Math.abs(a - b) <= eps, `${a} !~= ${b} (eps ${eps})`);

test("Beta(2,2) + 7 successes / 3 failures = Beta(9,5), mean 9/14", () => {
  const post = betaPosterior({ alpha: 2, beta: 2 }, 7, 3);
  assert.equal(post.alpha, 9);
  assert.equal(post.beta, 5);
  close(betaMean(post), 9 / 14);
  // predictive P(next success) = posterior mean for Beta-Binomial
  close(betaPredictive(post), 9 / 14);
  // mode = (9-1)/(9+5-2) = 8/12 = 2/3
  close(betaMode(post), 2 / 3);
  // variance = ab / ((a+b)^2 (a+b+1)) = 45 / (196*15) = 45/2940
  close(betaVariance(post), 45 / 2940);
});

test("uniform prior Beta(1,1): Laplace's rule of succession", () => {
  // 7 successes in 10 trials -> Beta(8,4), predictive 8/12 = 2/3,
  // not the raw frequency 0.7: the prior pulls toward 1/2.
  const post = betaPosterior({ alpha: 1, beta: 1 }, 7, 3);
  close(betaPredictive(post), 8 / 12);
  assert.ok(betaPredictive(post) < 0.7);
});

test("sequential Beta updates equal the batch update", () => {
  let p = { alpha: 2, beta: 2 };
  for (const outcome of [1, 1, 0, 1, 1, 1, 0, 1, 0, 1]) {
    p = betaPosterior(p, outcome, 1 - outcome);
  }
  // 7 successes, 3 failures in that sequence
  assert.deepEqual(p, { alpha: 9, beta: 5 });
});

test("more data at the same rate shrinks posterior variance", () => {
  const small = betaPosterior({ alpha: 1, beta: 1 }, 7, 3);
  const large = betaPosterior({ alpha: 1, beta: 1 }, 700, 300);
  close(betaMean(large), 701 / 1002);
  assert.ok(betaVariance(large) < betaVariance(small) / 50);
});

test("betaMode is null at the boundary regime", () => {
  assert.equal(betaMode({ alpha: 1, beta: 1 }), null);
  assert.equal(betaMode({ alpha: 0.5, beta: 2 }), null);
  close(betaMode({ alpha: 2, beta: 2 }), 0.5);
});

test("logGamma matches known values", () => {
  close(logGamma(1), 0, 1e-10); // Gamma(1) = 1
  close(logGamma(5), Math.log(24), 1e-10); // Gamma(5) = 4!
  close(logGamma(0.5), 0.5 * Math.log(Math.PI), 1e-10); // Gamma(1/2) = sqrt(pi)
});

test("Beta(1,1) pdf is uniform; Beta(2,2) pdf peaks at 0.5 with value 1.5", () => {
  // Beta(2,2): Gamma(4)/(Gamma(2)Gamma(2)) * t(1-t) = 6t(1-t); at 0.5 -> 1.5
  close(betaPdf(0.3, { alpha: 1, beta: 1 }), 1, 1e-10);
  close(betaPdf(0.5, { alpha: 2, beta: 2 }), 1.5, 1e-10);
  // numeric integral of Beta(9,5) pdf over (0,1) ≈ 1 (trapezoid)
  let integral = 0;
  const n = 20000;
  for (let i = 1; i < n; i++) integral += betaPdf(i / n, { alpha: 9, beta: 5 }) / n;
  close(integral, 1, 1e-3);
});

test("Normal-Normal: prior N(0,1), data [2,2], obs variance 1", () => {
  // precisions: prior 1, data 2/1 = 2 -> posterior variance 1/3
  // mean = (1*0 + (2+2)/1) / 3 = 4/3
  const post = normalPosterior({ mean: 0, variance: 1 }, [2, 2], 1);
  close(post.mean, 4 / 3);
  close(post.variance, 1 / 3);
  // predictive variance adds observation noise back: 1/3 + 1 = 4/3
  const pred = normalPredictive(post, 1);
  close(pred.mean, 4 / 3);
  close(pred.variance, 4 / 3);
});

test("Normal-Normal: no data returns the prior; strong prior resists data", () => {
  const same = normalPosterior({ mean: 5, variance: 2 }, [], 1);
  close(same.mean, 5);
  close(same.variance, 2);
  // prior variance 0.01 (precision 100) vs one obs at 10 (precision 1):
  // mean = (100*0 + 10) / 101 ≈ 0.099 — barely moves.
  const stubborn = normalPosterior({ mean: 0, variance: 0.01 }, [10], 1);
  close(stubborn.mean, 10 / 101);
  // weak prior variance 100, same observation: mean = (0.01*0 + 10)/1.01
  const weak = normalPosterior({ mean: 0, variance: 100 }, [10], 1);
  close(weak.mean, 10 / 1.01);
});

test("Normal-Normal: posterior mean is a precision-weighted blend", () => {
  // prior N(0, 4) precision 0.25; data mean 3, n=4, obs var 1 precision 4
  // mean = (0.25*0 + 4*3) / 4.25 = 12/4.25, variance 1/4.25
  const post = normalPosterior({ mean: 0, variance: 4 }, [3, 3, 3, 3], 1);
  close(post.mean, 12 / 4.25);
  close(post.variance, 1 / 4.25);
});

test("invalid conjugate inputs throw", () => {
  assert.throws(() => betaPosterior({ alpha: 0, beta: 1 }, 1, 1), RangeError);
  assert.throws(() => betaPosterior({ alpha: 1, beta: 1 }, -1, 0), RangeError);
  assert.throws(() => betaPosterior({ alpha: 1, beta: 1 }, 1.5, 0), RangeError);
  assert.throws(() => normalPosterior({ mean: 0, variance: 0 }, [1], 1), RangeError);
  assert.throws(() => normalPosterior({ mean: 0, variance: 1 }, [1], 0), RangeError);
  assert.throws(() => betaPdf(0, { alpha: 2, beta: 2 }), RangeError);
});
