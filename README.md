# bayes-theorem-lab

Bayes' theorem from first principles in TypeScript — how a belief
should move when evidence arrives, why a "99% accurate" medical test
can still be wrong five times out of six, and how to check whether a
classifier's probabilities mean what they say.

No ML library, no statistics package: discrete posteriors, sequential
log-odds updating, two conjugate-prior families, diagnostic-test
arithmetic, a Gaussian naive Bayes classifier, and Brier-score
calibration — all derived and implemented from scratch, all verified
against hand-computed values.

## Theory in 60 seconds

```
P(H | E) = P(E | H) * P(H) / P(E)        posterior ∝ likelihood × prior
```

In **odds form** the evidence term cancels, and in **log-odds form**
updating becomes addition — which is why sequential evidence is just
a running sum:

```
log posterior odds = log prior odds + log likelihood ratio   (per evidence)
```

A **conjugate prior** is a prior family closed under this update, so
learning is bookkeeping instead of integration:

| Model | Prior | Posterior after data |
|---|---|---|
| Beta-Binomial | θ ~ Beta(α, β) | Beta(α + successes, β + failures) |
| Normal-Normal (known σ²) | μ ~ N(m₀, v₀) | precisions add: 1/v = 1/v₀ + n/σ², mean = precision-weighted blend |

And the **base-rate fallacy**: sensitivity P(+ | sick) is not the
answer to "I tested positive, am I sick?" — that is
P(sick | +), which collapses when prevalence is low. Natural
frequencies make it visible: at 1% prevalence with a 99%-sensitive,
95%-specific test, 10,000 people yield 99 true positives and 495
false positives, so P(sick | +) = 99/594 = 1/6 ≈ 16.7%
(Gigerenzer & Hoffrage, 1995; see [docs/RESEARCH.md](docs/RESEARCH.md)).

## What's implemented

- `src/bayes.ts` — `posteriorDiscrete`, `bayesBinary`, odds/log-odds
  conversions, `sequentialLogOdds` (full belief trajectory)
- `src/conjugate.ts` — Beta-Binomial posterior/mean/variance/mode/
  predictive/pdf (Lanczos log-gamma), Normal-Normal posterior and
  predictive with known observation variance
- `src/diagnostic.ts` — PPV/NPV, likelihood ratios, natural
  frequencies, PPV-vs-prevalence sweep
- `src/naive-bayes.ts` — Gaussian naive Bayes from scratch (log-space,
  log-sum-exp normalization) + seeded synthetic data generator
- `src/calibration.ts` — Brier score, log loss, calibration bins, ECE
- `src/rng.ts` — seeded mulberry32 PRNG + Box-Muller Gaussians
  (no `Math.random()`: every dataset here is reproducible)

## Run it

Requires Node ≥ 20.

```bash
npm install
npm test        # build + 31 node:test tests, hand-computed anchors
npm run demo    # full walkthrough (output below)
npm run verify  # 6 hand-checkable PASS/FAIL assertions
npm run examples
```

## Real output

`npm run demo` (actual run, saved verbatim in
`examples/demo-output.txt`):

```
== 1. Discrete posterior: two hypotheses ==
priors [0.5, 0.5], likelihoods [0.9, 0.1] -> posterior [0.9000, 0.1000]

== 2. Sequential log-odds updating ==
prior P(H) = 0.10; evidence LRs: 4 (for), 4 (for), 0.25 (against)
  step 0: P(H) = 0.1000
  step 1: P(H) = 0.3077
  step 2: P(H) = 0.6400
  step 3: P(H) = 0.3077
  (LRs multiply to 4, so we end where one LR=4 step would land)

== 3. Base-rate fallacy: the medical test ==
prevalence 1%, sensitivity 99%, specificity 95%
natural frequencies per 10000: TP=99, FP=495, FN=1, TN=9405
P(sick | positive) = 99/(99+495) = 0.1667
P(healthy | negative) = 0.9999, LR+ = 19.80, LR- = 0.0105
same test, PPV as prevalence (base rate) grows:
  prevalence 0.001 -> PPV 0.0194
  prevalence 0.010 -> PPV 0.1667
  prevalence 0.050 -> PPV 0.5103
  prevalence 0.100 -> PPV 0.6875
  prevalence 0.500 -> PPV 0.9519

== 4. Beta-Binomial conjugate prior ==
prior Beta(2, 2) mean 0.5000; observe 7 successes, 3 failures
posterior Beta(9, 5) mean 0.6429 (= 9/14), mode 0.6667 (= 8/12), variance 0.015306
posterior predictive P(next success) = 0.6429

== 5. Normal-Normal conjugate prior (known observation variance) ==
prior N(0, 1), data [1.8, 2.2, 1.9, 2.1], observation variance 1
posterior mean 1.6000, variance 0.2000 (= 1/5)
predictive for next observation: mean 1.6000, variance 1.2000

== 6. Gaussian naive Bayes on seeded synthetic data ==
train n=400 (seed 42), test n=400 (seed 7)
class means: [-1.420, -1.121] vs [1.590, 1.092]
train accuracy 0.9700, test accuracy 0.9625

== 7. Calibration of the naive Bayes probabilities (test set) ==
Brier score 0.0269 (always-50% baseline = 0.2500)
log loss    0.1017
ECE (10 bins) 0.0177
bin        n   mean forecast   event rate
[0.0, 0.1)  182   0.0057          0.0055
[0.1, 0.2)   12   0.1468          0.1667
[0.2, 0.3)    3   0.2657          0.3333
[0.3, 0.4)    5   0.3514          0.6000
[0.4, 0.5)    5   0.4250          0.8000
[0.5, 0.6)    2   0.5322          1.0000
[0.6, 0.7)    5   0.6837          1.0000
[0.7, 0.8)    5   0.7444          0.8000
[0.8, 0.9)    10   0.8454          0.9000
[0.9, 1.0)  171   0.9892          0.9883
```

Honest reading of the calibration table: the two extreme bins hold
353 of 400 predictions and are well calibrated (0.0057 forecast vs
0.0055 observed; 0.9892 vs 0.9883). The middle bins have 2–12 samples
each, so their event rates are noise-dominated — that is exactly why
ECE weights by bin count, and why a single Brier number (0.0269 vs
the 0.25 always-50% baseline) is reported alongside the bins rather
than instead of them. The synthetic classes are truly Gaussian with
independent features, so naive Bayes is well specified here; on real
correlated features its probabilities are typically overconfident
even when its labels are right.

## Project structure

```
src/bayes.ts        discrete posterior, odds/log-odds, sequential updating
src/conjugate.ts    Beta-Binomial + Normal-Normal conjugate priors
src/diagnostic.ts   sensitivity/specificity -> PPV/NPV, natural frequencies
src/naive-bayes.ts  Gaussian naive Bayes from scratch + synthetic data
src/calibration.ts  Brier score, log loss, calibration bins, ECE
src/rng.ts          seeded mulberry32 + Box-Muller
src/cli.ts          demo | verify
src/index.ts        public exports
test/               node:test suites (hand-computed anchors throughout)
examples/           runnable examples + saved real demo output
docs/RESEARCH.md    sources: Bishop PRML, Murphy PML, Gigerenzer, Brier
```

## Design decisions

- **Hand-checkable anchors first.** The medical example
  (0.0099/(0.0099+0.0495) = 1/6) and Beta(2,2)+7S/3F → Beta(9,5),
  mean 9/14, are derived in test comments and asserted exactly;
  classifier quality is asserted as a range, because the synthetic
  class clouds overlap (Bayes-optimal accuracy ≈ 96%).
- **Log space where it matters.** Sequential updating adds log-LRs;
  naive Bayes sums log-densities and normalizes with log-sum-exp, so
  neither underflows.
- **Natural frequencies always.** `diagnosticTest` returns expected
  TP/FP/TN/FN counts next to PPV/NPV, following Gigerenzer &
  Hoffrage's frequency-format finding.
- **Fail loudly.** Invalid probabilities, counts, and variances throw
  `RangeError` instead of silently returning NaN-flavored nonsense.
- **Limits.** Normal-Normal assumes known observation variance;
  naive Bayes assumes conditional independence; calibration bins are
  equal-width. Each is stated where it is implemented, not hidden.

## References

1. Christopher M. Bishop, *Pattern Recognition and Machine Learning*,
   Springer, 2006. <http://link.springer.com/gp/book/9780387310732>
2. Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction*,
   MIT Press, 2022.
   <https://mitpress.mit.edu/9780262046824/probabilistic-machine-learning/>
3. Gerd Gigerenzer and Ulrich Hoffrage, "How to Improve Bayesian
   Reasoning without Instruction: Frequency Formats", *Psychological
   Review* 102(4), 684–704, 1995. Summary:
   <https://www.simplypsychology.org/base-rate-fallacy.html>
4. "Brier score", Wikipedia (definition, properness, 0.25 baseline).
   <https://en.wikipedia.org/wiki/Brier_score>

Full notes on what each source contributed: [docs/RESEARCH.md](docs/RESEARCH.md).

## License

MIT — see [LICENSE](LICENSE).
