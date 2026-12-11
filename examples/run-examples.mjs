// Runnable examples. Build first: `npm run build`, then
// `node examples/run-examples.mjs` (or just `npm run examples`).
import {
  betaPosterior,
  betaPredictive,
  brierScore,
  diagnosticTest,
  fitGaussianNB,
  generateSynthetic,
  predictProba,
  sequentialLogOdds,
} from "../dist/index.js";

console.log("== 1. A coin that keeps landing heads ==");
console.log("Prior Beta(2, 2). Watch the predictive probability move:");
let belief = { alpha: 2, beta: 2 };
for (const flip of [1, 1, 1, 0, 1, 1, 1, 1, 0, 1]) {
  belief = betaPosterior(belief, flip, 1 - flip);
  console.log(
    `  flip ${flip} -> Beta(${belief.alpha}, ${belief.beta}), ` +
      `P(next heads) = ${betaPredictive(belief).toFixed(4)}`,
  );
}

console.log("\n== 2. Two positive tests in a row (sequential updating) ==");
const med = diagnosticTest(0.01, 0.99, 0.95);
console.log(
  `One positive: P(sick) = ${med.ppv.toFixed(4)} (LR+ = ${med.lrPlus.toFixed(1)}). ` +
    "A second independent positive multiplies the odds by LR+ again:",
);
const traj = sequentialLogOdds(0.01, [med.lrPlus, med.lrPlus]);
console.log(`  prior ${traj[0].toFixed(4)} -> after 1st ${traj[1].toFixed(4)} -> after 2nd ${traj[2].toFixed(4)}`);
console.log("  (independence is an assumption: a repeat of the same flawed test is not independent evidence)");

console.log("\n== 3. Naive Bayes + Brier score on seeded data ==");
const train = generateSynthetic(42, 200);
const testSet = generateSynthetic(7, 200);
const model = fitGaussianNB(train.X, train.y);
const probs = testSet.X.map((x) => predictProba(model, x)[1]);
console.log(`test Brier score ${brierScore(probs, testSet.y).toFixed(4)} vs 0.2500 for always answering 50%`);
