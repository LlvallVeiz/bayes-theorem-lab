/**
 * Scoring probabilistic predictions: is "70% confident" right 70%
 * of the time?
 *
 * - Brier score: mean squared error between forecast probability and
 *   the 0/1 outcome. A strictly proper scoring rule (Brier, 1950):
 *   in expectation you minimize it by reporting your true belief.
 *   Lower is better; always forecasting 0.5 scores exactly 0.25.
 * - Log loss: -mean log P(actual outcome). Also proper, but punishes
 *   confident mistakes far more harshly than Brier.
 * - Calibration bins / ECE: group forecasts by stated probability,
 *   compare each bin's mean forecast with its observed event rate.
 *   ECE (expected calibration error) is the count-weighted average
 *   gap. Brier alone is not a calibration proof — it mixes
 *   calibration with sharpness — which is why both live here.
 */

function assertForecasts(probs: number[], labels: number[]): void {
  if (probs.length === 0 || probs.length !== labels.length) {
    throw new RangeError(
      `probs and labels must have equal non-zero length, got ${probs.length} and ${labels.length}`,
    );
  }
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i]!;
    const y = labels[i]!;
    if (!Number.isFinite(p) || p < 0 || p > 1) {
      throw new RangeError(`probs[${i}] must be in [0, 1], got ${p}`);
    }
    if (y !== 0 && y !== 1) throw new RangeError(`labels[${i}] must be 0 or 1, got ${y}`);
  }
}

/** Brier score: mean (p - y)^2. 0 is perfect, 0.25 is "always 50%". */
export function brierScore(probs: number[], labels: number[]): number {
  assertForecasts(probs, labels);
  let sum = 0;
  for (let i = 0; i < probs.length; i++) sum += (probs[i]! - labels[i]!) ** 2;
  return sum / probs.length;
}

/** Mean negative log-likelihood of the outcomes, probabilities clipped at eps. */
export function logLoss(probs: number[], labels: number[], eps = 1e-15): number {
  assertForecasts(probs, labels);
  if (!(eps > 0 && eps < 0.5)) throw new RangeError(`eps must be in (0, 0.5), got ${eps}`);
  let sum = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]!));
    sum += labels[i] === 1 ? Math.log(p) : Math.log(1 - p);
  }
  return -sum / probs.length;
}

export interface CalibrationBin {
  lower: number;
  upper: number;
  count: number;
  /** Mean stated probability in the bin (null when empty). */
  meanForecast: number | null;
  /** Observed fraction of positives in the bin (null when empty). */
  eventRate: number | null;
}

/** Equal-width calibration bins over [0, 1]; the last bin includes 1. */
export function calibrationBins(
  probs: number[],
  labels: number[],
  nBins = 10,
): CalibrationBin[] {
  assertForecasts(probs, labels);
  if (!Number.isInteger(nBins) || nBins <= 0) {
    throw new RangeError(`nBins must be a positive integer, got ${nBins}`);
  }
  const bins: CalibrationBin[] = Array.from({ length: nBins }, (_, i) => ({
    lower: i / nBins,
    upper: (i + 1) / nBins,
    count: 0,
    meanForecast: null,
    eventRate: null,
  }));
  const forecastSums = new Array<number>(nBins).fill(0);
  const labelSums = new Array<number>(nBins).fill(0);
  for (let i = 0; i < probs.length; i++) {
    const idx = Math.min(nBins - 1, Math.floor(probs[i]! * nBins));
    bins[idx]!.count++;
    forecastSums[idx]! += probs[i]!;
    labelSums[idx]! += labels[i]!;
  }
  for (let i = 0; i < nBins; i++) {
    if (bins[i]!.count > 0) {
      bins[i]!.meanForecast = forecastSums[i]! / bins[i]!.count;
      bins[i]!.eventRate = labelSums[i]! / bins[i]!.count;
    }
  }
  return bins;
}

/** Expected calibration error: count-weighted |meanForecast - eventRate|. */
export function expectedCalibrationError(
  probs: number[],
  labels: number[],
  nBins = 10,
): number {
  const bins = calibrationBins(probs, labels, nBins);
  let weighted = 0;
  for (const bin of bins) {
    if (bin.count > 0) {
      weighted += bin.count * Math.abs(bin.meanForecast! - bin.eventRate!);
    }
  }
  return weighted / probs.length;
}
