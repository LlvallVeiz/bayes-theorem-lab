// Gaussian naive Bayes on seeded synthetic data + calibration scores.
// Exact values are asserted only where they are hand-computable;
// classifier quality is asserted as a range (the class clouds overlap,
// so 100% would itself be a bug signal).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  accuracy,
  brierScore,
  calibrationBins,
  expectedCalibrationError,
  fitGaussianNB,
  generateSynthetic,
  logLoss,
  predict,
  predictProba,
} from "../dist/index.js";

const close = (a, b, eps = 1e-12) =>
  assert.ok(Math.abs(a - b) <= eps, `${a} !~= ${b} (eps ${eps})`);

test("fit recovers hand-computed means/variances on tiny data", () => {
  // class 0 points [0,0],[2,0] -> means [1,0], variances [1, 0->floored]
  // class 1 points [4,2],[6,2] -> means [5,2], variances [1, 0->floored]
  const model = fitGaussianNB(
    [
      [0, 0],
      [2, 0],
      [4, 2],
      [6, 2],
    ],
    [0, 0, 1, 1],
  );
  assert.deepEqual(model.classes, [0, 1]);
  close(model.means[0][0], 1);
  close(model.means[0][1], 0);
  close(model.means[1][0], 5);
  close(model.means[1][1], 2);
  close(model.variances[0][0], 1);
  close(model.logPriors[0], Math.log(0.5));
  assert.equal(predict(model, [1, 0]), 0);
  assert.equal(predict(model, [5, 2]), 1);
});

test("predictProba sums to 1 and favors the nearer class center", () => {
  const train = generateSynthetic(42, 200);
  const model = fitGaussianNB(train.X, train.y);
  const p1 = predictProba(model, [1.5, 1]); // class-1 center
  close(p1[0] + p1[1], 1);
  assert.ok(p1[1] > 0.9, `expected confident class 1, got ${p1[1]}`);
  const p0 = predictProba(model, [-1.5, -1]); // class-0 center
  assert.ok(p0[0] > 0.9, `expected confident class 0, got ${p0[0]}`);
  // midpoint between centers: near 50/50 (priors are balanced)
  const pm = predictProba(model, [0, 0]);
  assert.ok(pm[1] > 0.3 && pm[1] < 0.7, `midpoint should be uncertain, got ${pm[1]}`);
});

test("seeded synthetic data: generation is reproducible", () => {
  const a = generateSynthetic(42, 5);
  const b = generateSynthetic(42, 5);
  assert.deepEqual(a, b);
  const c = generateSynthetic(43, 5);
  assert.notDeepEqual(a.X, c.X);
});

test("naive Bayes generalizes: held-out accuracy in a sane range", () => {
  const train = generateSynthetic(42, 200);
  const testSet = generateSynthetic(7, 200);
  const model = fitGaussianNB(train.X, train.y);
  const trainAcc = accuracy(model, train.X, train.y);
  const testAcc = accuracy(model, testSet.X, testSet.y);
  // Bayes-optimal accuracy for these overlapping Gaussians is ~96%;
  // assert a band, not a point value.
  assert.ok(trainAcc > 0.85 && trainAcc <= 1, `trainAcc ${trainAcc}`);
  assert.ok(testAcc > 0.85 && testAcc <= 1, `testAcc ${testAcc}`);
});

test("Brier score by hand", () => {
  close(brierScore([0.9, 0.1], [1, 0]), 0.01); // (0.1^2 + 0.1^2)/2
  close(brierScore([0.5, 0.5, 0.5], [1, 0, 1]), 0.25); // always-50% baseline
  close(brierScore([1, 0], [1, 0]), 0); // perfect
  close(brierScore([0, 1], [1, 0]), 1); // perfectly wrong
});

test("log loss by hand", () => {
  close(logLoss([0.9, 0.1], [1, 0]), -Math.log(0.9));
  close(logLoss([0.5], [1]), Math.LN2);
  // confident mistake is punished far beyond Brier's cap of 1
  assert.ok(logLoss([0.999], [0]) > 6);
});

test("calibration bins and ECE by hand", () => {
  // 4 forecasts in bin [0.8,0.9): mean forecast 0.85, 3/4 positive
  // 4 forecasts in bin [0.1,0.2): mean forecast 0.15, 1/4 positive
  const probs = [0.85, 0.85, 0.85, 0.85, 0.15, 0.15, 0.15, 0.15];
  const labels = [1, 1, 1, 0, 1, 0, 0, 0];
  const bins = calibrationBins(probs, labels, 10);
  assert.equal(bins[8].count, 4);
  close(bins[8].meanForecast, 0.85);
  close(bins[8].eventRate, 0.75);
  assert.equal(bins[1].count, 4);
  close(bins[1].eventRate, 0.25);
  assert.equal(bins[5].count, 0);
  assert.equal(bins[5].meanForecast, null);
  // ECE = (4*|0.85-0.75| + 4*|0.15-0.25|)/8 = 0.1
  close(expectedCalibrationError(probs, labels, 10), 0.1);
});

test("naive Bayes probabilities beat the 0.25 Brier baseline on test data", () => {
  const train = generateSynthetic(42, 200);
  const testSet = generateSynthetic(7, 200);
  const model = fitGaussianNB(train.X, train.y);
  const probs = testSet.X.map((x) => predictProba(model, x)[1]);
  const brier = brierScore(probs, testSet.y);
  assert.ok(brier < 0.25, `Brier ${brier} should beat always-50%`);
  assert.ok(brier > 0, "Brier 0 would mean suspicious perfect forecasts");
  const ece = expectedCalibrationError(probs, testSet.y, 10);
  assert.ok(ece >= 0 && ece < 0.2, `ECE ${ece} out of sane range`);
});

test("invalid classifier / scoring inputs throw", () => {
  assert.throws(() => fitGaussianNB([], []), RangeError);
  assert.throws(() => fitGaussianNB([[1]], [0, 1]), RangeError);
  assert.throws(() => brierScore([1.2], [1]), RangeError);
  assert.throws(() => brierScore([0.5], [2]), RangeError);
  assert.throws(() => calibrationBins([0.5], [1], 0), RangeError);
});
