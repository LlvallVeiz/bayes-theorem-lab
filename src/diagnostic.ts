/**
 * Diagnostic-test arithmetic and the base-rate fallacy.
 *
 * Sensitivity = P(positive | sick), specificity = P(negative | healthy).
 * Neither answers the patient's question. That is the positive
 * predictive value P(sick | positive), which depends on prevalence
 * (the base rate) through Bayes' theorem:
 *
 *   PPV = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
 *
 * When prevalence is tiny, even a very accurate test produces mostly
 * false positives, because the healthy pool feeding false alarms is
 * enormous. Gigerenzer & Hoffrage (1995) showed people reason far
 * better about this when the same numbers are stated as natural
 * frequencies (counts out of a concrete population) — so this module
 * always returns those counts alongside the probabilities.
 * See docs/RESEARCH.md.
 */
import { assertProbability, bayesBinary } from "./bayes";

export interface DiagnosticResult {
  prevalence: number;
  sensitivity: number;
  specificity: number;
  /** P(sick | positive) — the number a patient actually asks for. */
  ppv: number;
  /** P(healthy | negative). */
  npv: number;
  falsePositiveRate: number;
  falseNegativeRate: number;
  /** Likelihood ratio of a positive result: sens / (1 - spec). */
  lrPlus: number;
  /** Likelihood ratio of a negative result: (1 - sens) / spec. */
  lrMinus: number;
  /** Natural frequencies in a concrete population (expected counts). */
  population: number;
  truePositives: number;
  falsePositives: number;
  trueNegatives: number;
  falseNegatives: number;
}

export function diagnosticTest(
  prevalence: number,
  sensitivity: number,
  specificity: number,
  population = 10_000,
): DiagnosticResult {
  assertProbability(prevalence, "prevalence");
  assertProbability(sensitivity, "sensitivity");
  assertProbability(specificity, "specificity");
  if (!Number.isInteger(population) || population <= 0) {
    throw new RangeError(`population must be a positive integer, got ${population}`);
  }
  const fpr = 1 - specificity;
  const fnr = 1 - sensitivity;
  const ppv = bayesBinary(prevalence, sensitivity, fpr);
  const npv = bayesBinary(1 - prevalence, specificity, fnr);

  const sick = prevalence * population;
  const healthy = population - sick;
  return {
    prevalence,
    sensitivity,
    specificity,
    ppv,
    npv,
    falsePositiveRate: fpr,
    falseNegativeRate: fnr,
    lrPlus: fpr === 0 ? Infinity : sensitivity / fpr,
    lrMinus: specificity === 0 ? Infinity : fnr / specificity,
    population,
    truePositives: sick * sensitivity,
    falsePositives: healthy * fpr,
    trueNegatives: healthy * specificity,
    falseNegatives: sick * fnr,
  };
}

/**
 * PPV as prevalence sweeps a list of base rates, test fixed. This is
 * the table that makes the base-rate fallacy visible: the same test
 * goes from near-useless (rare disease) to trustworthy (common one).
 */
export function ppvByPrevalence(
  prevalences: number[],
  sensitivity: number,
  specificity: number,
): { prevalence: number; ppv: number }[] {
  return prevalences.map((prevalence) => ({
    prevalence,
    ppv: diagnosticTest(prevalence, sensitivity, specificity).ppv,
  }));
}
