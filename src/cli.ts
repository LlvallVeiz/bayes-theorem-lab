#!/usr/bin/env node
/**
 * CLI demo. Every number printed here is computed live from the
 * library code — the README quotes a real run of this exact output.
 *
 *   node dist/cli.js demo    (default) full walkthrough
 *   node dist/cli.js verify  hand-checkable assertions, PASS/FAIL
 */
import { posteriorDiscrete, sequentialLogOdds } from "./bayes";
import {
  betaMean,
  betaMode,
  betaPosterior,
  betaPredictive,
  betaVariance,
  normalPosterior,
  normalPredictive,
} from "./conjugate";
import { diagnosticTest, ppvByPrevalence } from "./diagnostic";
import { accuracy, fitGaussianNB, generateSynthetic, predictProba } from "./naive-bayes";
import { brierScore, calibrationBins, expectedCalibrationError, logLoss } from "./calibration";

const fmt = (x: number, digits = 4): string => x.toFixed(digits);
/** Expected counts: show integers cleanly, keep fractions honest. */
const count = (x: number): string =>
  Math.abs(x - Math.round(x)) < 1e-9 ? String(Math.round(x)) : x.toFixed(2);

function demo(): void {
  console.log("== 1. Discrete posterior: two hypotheses ==");
  const post = posteriorDiscrete([0.5, 0.5], [0.9, 0.1]);
  console.log(`priors [0.5, 0.5], likelihoods [0.9, 0.1] -> posterior [${post.map((p) => fmt(p)).join(", ")}]`);

  console.log("\n== 2. Sequential log-odds updating ==");
  console.log("prior P(H) = 0.10; evidence LRs: 4 (for), 4 (for), 0.25 (against)");
  const trajectory = sequentialLogOdds(0.1, [4, 4, 0.25]);
  trajectory.forEach((p, i) => {
    console.log(`  step ${i}: P(H) = ${fmt(p)}`);
  });
  console.log("  (LRs multiply to 4, so we end where one LR=4 step would land)");

  console.log("\n== 3. Base-rate fallacy: the medical test ==");
  const med = diagnosticTest(0.01, 0.99, 0.95, 10_000);
  console.log("prevalence 1%, sensitivity 99%, specificity 95%");
  console.log(
    `natural frequencies per ${med.population}: TP=${count(med.truePositives)}, FP=${count(med.falsePositives)}, ` +
      `FN=${count(med.falseNegatives)}, TN=${count(med.trueNegatives)}`,
  );
  console.log(
    `P(sick | positive) = ${count(med.truePositives)}/(${count(med.truePositives)}+${count(med.falsePositives)}) = ${fmt(med.ppv)}`,
  );
  console.log(`P(healthy | negative) = ${fmt(med.npv)}, LR+ = ${fmt(med.lrPlus, 2)}, LR- = ${fmt(med.lrMinus)}`);
  console.log("same test, PPV as prevalence (base rate) grows:");
  for (const row of ppvByPrevalence([0.001, 0.01, 0.05, 0.1, 0.5], 0.99, 0.95)) {
    console.log(`  prevalence ${fmt(row.prevalence, 3)} -> PPV ${fmt(row.ppv)}`);
  }

  console.log("\n== 4. Beta-Binomial conjugate prior ==");
  const prior = { alpha: 2, beta: 2 };
  const posterior = betaPosterior(prior, 7, 3);
  console.log(`prior Beta(2, 2) mean ${fmt(betaMean(prior))}; observe 7 successes, 3 failures`);
  console.log(
    `posterior Beta(${posterior.alpha}, ${posterior.beta}) mean ${fmt(betaMean(posterior))} (= 9/14), ` +
      `mode ${fmt(betaMode(posterior)!)} (= 8/12), variance ${fmt(betaVariance(posterior), 6)}`,
  );
  console.log(`posterior predictive P(next success) = ${fmt(betaPredictive(posterior))}`);

  console.log("\n== 5. Normal-Normal conjugate prior (known observation variance) ==");
  const nPrior = { mean: 0, variance: 1 };
  const data = [1.8, 2.2, 1.9, 2.1];
  const nPost = normalPosterior(nPrior, data, 1);
  const predictive = normalPredictive(nPost, 1);
  console.log(`prior N(0, 1), data [${data.join(", ")}], observation variance 1`);
  console.log(`posterior mean ${fmt(nPost.mean)}, variance ${fmt(nPost.variance)} (= 1/5)`);
  console.log(`predictive for next observation: mean ${fmt(predictive.mean)}, variance ${fmt(predictive.variance)}`);

  console.log("\n== 6. Gaussian naive Bayes on seeded synthetic data ==");
  const train = generateSynthetic(42, 200);
  const test = generateSynthetic(7, 200);
  const model = fitGaussianNB(train.X, train.y);
  const trainAcc = accuracy(model, train.X, train.y);
  const testAcc = accuracy(model, test.X, test.y);
  console.log(`train n=${train.X.length} (seed 42), test n=${test.X.length} (seed 7)`);
  console.log(`class means: ${model.means.map((m) => `[${m.map((v) => fmt(v, 3)).join(", ")}]`).join(" vs ")}`);
  console.log(`train accuracy ${fmt(trainAcc)}, test accuracy ${fmt(testAcc)}`);

  console.log("\n== 7. Calibration of the naive Bayes probabilities (test set) ==");
  const probs = test.X.map((x) => predictProba(model, x)[1]!);
  console.log(`Brier score ${fmt(brierScore(probs, test.y))} (always-50% baseline = 0.2500)`);
  console.log(`log loss    ${fmt(logLoss(probs, test.y))}`);
  console.log(`ECE (10 bins) ${fmt(expectedCalibrationError(probs, test.y, 10))}`);
  console.log("bin        n   mean forecast   event rate");
  for (const bin of calibrationBins(probs, test.y, 10)) {
    if (bin.count === 0) continue;
    console.log(
      `[${fmt(bin.lower, 1)}, ${fmt(bin.upper, 1)})  ${String(bin.count).padStart(3)}   ` +
        `${fmt(bin.meanForecast!)}          ${fmt(bin.eventRate!)}`,
    );
  }
}

function verify(): boolean {
  let ok = true;
  const check = (label: string, cond: boolean, detail = ""): void => {
    console.log(`${cond ? "PASS" : "FAIL"}  ${label}${detail ? `  (${detail})` : ""}`);
    if (!cond) ok = false;
  };
  const close = (a: number, b: number, eps = 1e-12): boolean => Math.abs(a - b) <= eps;

  const med = diagnosticTest(0.01, 0.99, 0.95);
  check("medical PPV = 0.0099/(0.0099+0.0495) = 1/6", close(med.ppv, 1 / 6), fmt(med.ppv, 6));

  const post = betaPosterior({ alpha: 2, beta: 2 }, 7, 3);
  check("Beta(2,2)+7S/3F = Beta(9,5), mean 9/14", post.alpha === 9 && post.beta === 5 && close(betaMean(post), 9 / 14));

  const traj = sequentialLogOdds(0.1, [4, 4, 0.25]);
  check("sequential LRs 4*4*0.25 = one LR of 4", close(traj[3]!, sequentialLogOdds(0.1, [4])[1]!));

  const nPost = normalPosterior({ mean: 0, variance: 1 }, [2, 2], 1);
  check("Normal posterior mean 4/3, variance 1/3", close(nPost.mean, 4 / 3) && close(nPost.variance, 1 / 3));

  check("Brier of [0.9, 0.1] vs [1, 0] = 0.01", close(brierScore([0.9, 0.1], [1, 0]), 0.01));

  const train = generateSynthetic(42, 200);
  const test = generateSynthetic(7, 200);
  const model = fitGaussianNB(train.X, train.y);
  const testAcc = accuracy(model, test.X, test.y);
  check("naive Bayes test accuracy in (0.85, 1.0]", testAcc > 0.85 && testAcc <= 1, fmt(testAcc));

  console.log(ok ? "\nAll checks passed." : "\nSome checks FAILED.");
  return ok;
}

const command = process.argv[2] ?? "demo";
if (command === "demo") {
  demo();
} else if (command === "verify") {
  if (!verify()) process.exitCode = 1;
} else {
  console.error(`unknown command "${command}"; use demo or verify`);
  process.exitCode = 2;
}
