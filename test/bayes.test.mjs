// Hand-computed checks for discrete Bayes, log-odds updating, and the
// diagnostic-test / base-rate arithmetic. Every expected value below
// is derived in the comment next to it, not copied from program output.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  bayesBinary,
  diagnosticTest,
  logOdds,
  odds,
  posteriorDiscrete,
  ppvByPrevalence,
  probFromLogOdds,
  probFromOdds,
  sequentialLogOdds,
} from "../dist/index.js";

const close = (a, b, eps = 1e-12) =>
  assert.ok(Math.abs(a - b) <= eps, `${a} !~= ${b} (eps ${eps})`);

test("discrete posterior: equal priors, likelihoods 0.9 vs 0.1", () => {
  // posterior ∝ [0.5*0.9, 0.5*0.1] = [0.45, 0.05] -> [0.9, 0.1]
  const post = posteriorDiscrete([0.5, 0.5], [0.9, 0.1]);
  close(post[0], 0.9);
  close(post[1], 0.1);
  close(post[0] + post[1], 1);
});

test("discrete posterior: unnormalized priors are normalized", () => {
  // priors [2, 1] -> [2/3, 1/3]; likelihoods equal -> posterior = prior
  const post = posteriorDiscrete([2, 1], [0.3, 0.3]);
  close(post[0], 2 / 3);
  close(post[1], 1 / 3);
});

test("discrete posterior: three hypotheses by hand", () => {
  // priors [0.2, 0.3, 0.5], likelihoods [1, 0.5, 0.1]
  // unnormalized [0.2, 0.15, 0.05], evidence 0.4 -> [0.5, 0.375, 0.125]
  const post = posteriorDiscrete([0.2, 0.3, 0.5], [1, 0.5, 0.1]);
  close(post[0], 0.5);
  close(post[1], 0.375);
  close(post[2], 0.125);
});

test("binary Bayes matches the discrete form", () => {
  close(bayesBinary(0.5, 0.9, 0.1), 0.9);
  close(bayesBinary(0.01, 0.99, 0.05), posteriorDiscrete([0.01, 0.99], [0.99, 0.05])[0]);
});

test("odds / log-odds round-trip", () => {
  close(odds(0.75), 3); // 0.75 / 0.25
  close(probFromOdds(3), 0.75);
  close(logOdds(0.5), 0);
  for (const p of [0.01, 0.1, 0.5, 0.9, 0.99]) close(probFromLogOdds(logOdds(p)), p);
});

test("sequential log-odds: trajectory by hand", () => {
  // prior 0.1 -> odds 1/9. LR 4 -> odds 4/9 -> p = 4/13.
  // LR 4 again -> odds 16/9 -> p = 16/25 = 0.64.
  // LR 0.25 -> back to odds 4/9 -> p = 4/13.
  const traj = sequentialLogOdds(0.1, [4, 4, 0.25]);
  assert.equal(traj.length, 4);
  close(traj[0], 0.1);
  close(traj[1], 4 / 13);
  close(traj[2], 0.64);
  close(traj[3], 4 / 13);
});

test("sequential updating is order-invariant in the final value", () => {
  const a = sequentialLogOdds(0.3, [2, 5, 0.1, 3]).at(-1);
  const b = sequentialLogOdds(0.3, [0.1, 3, 2, 5]).at(-1);
  close(a, b);
  // and equals one combined LR of 2*5*0.1*3 = 3
  close(a, sequentialLogOdds(0.3, [3]).at(-1));
});

test("uninformative evidence (LR = 1) does not move belief", () => {
  close(sequentialLogOdds(0.42, [1, 1, 1]).at(-1), 0.42);
});

test("medical test: prevalence 1%, sensitivity 99%, specificity 95%", () => {
  // By hand: PPV = 0.99*0.01 / (0.99*0.01 + 0.05*0.99)
  //              = 0.0099 / (0.0099 + 0.0495) = 0.0099/0.0594 = 1/6 ≈ 0.1667
  const r = diagnosticTest(0.01, 0.99, 0.95, 10_000);
  close(r.ppv, 0.0099 / (0.0099 + 0.0495));
  close(r.ppv, 1 / 6);
  // Natural frequencies per 10,000: 100 sick -> 99 TP, 1 FN;
  // 9,900 healthy -> 495 FP, 9,405 TN. PPV = 99/(99+495) = 99/594 = 1/6.
  close(r.truePositives, 99);
  close(r.falsePositives, 495);
  close(r.falseNegatives, 1);
  close(r.trueNegatives, 9405);
  close(r.truePositives / (r.truePositives + r.falsePositives), r.ppv);
  // NPV = 9405/(9405+1); LR+ = 0.99/0.05 = 19.8; LR- = 0.01/0.95
  close(r.npv, 9405 / 9406);
  close(r.lrPlus, 19.8);
  close(r.lrMinus, 0.01 / 0.95);
});

test("base rate drives PPV for a fixed test", () => {
  const rows = ppvByPrevalence([0.001, 0.01, 0.1, 0.5], 0.99, 0.95);
  for (let i = 1; i < rows.length; i++) {
    assert.ok(rows[i].ppv > rows[i - 1].ppv, "PPV must increase with prevalence");
  }
  // prevalence 0.5: PPV = 0.495/(0.495+0.025) = 0.495/0.52
  close(rows[3].ppv, 0.495 / 0.52);
  // rare disease: even this good test is mostly false alarms
  assert.ok(rows[0].ppv < 0.02);
});

test("invalid inputs throw instead of returning nonsense", () => {
  assert.throws(() => posteriorDiscrete([0.5], [0.5, 0.5]), RangeError);
  assert.throws(() => posteriorDiscrete([0, 0], [0.5, 0.5]), RangeError);
  assert.throws(() => posteriorDiscrete([0.5, 0.5], [0, 0]), RangeError);
  assert.throws(() => bayesBinary(1.5, 0.9, 0.1), RangeError);
  assert.throws(() => logOdds(0), RangeError);
  assert.throws(() => logOdds(1), RangeError);
  assert.throws(() => sequentialLogOdds(0.5, [0]), RangeError);
  assert.throws(() => diagnosticTest(0.01, 0.99, 1.2), RangeError);
});
