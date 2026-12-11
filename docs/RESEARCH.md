# Research notes

Sources actually consulted for this lab, and what each one contributed.
URLs are copied from the search results used during development.

## 1. Bayes' theorem, conjugate priors (Beta-Binomial, Normal-Normal)

- Christopher M. Bishop, *Pattern Recognition and Machine Learning*
  (Springer, 2006), Chapter 1 (Bayes' theorem, eq. 1.12 in the
  numbering quoted by the copy consulted) and Chapter 2 "Probability
  Distributions" (Beta distribution as conjugate prior for a binary
  variable; Gaussian conjugate prior for a mean with known precision).
  Publisher page: <http://link.springer.com/gp/book/9780387310732>
  - Chapter 2's Beta-Bernoulli/Binomial pairing is exactly
    `src/conjugate.ts`: prior Beta(a, b), posterior
    Beta(a + successes, b + failures), mean a/(a+b), variance
    ab/((a+b)^2 (a+b+1)).
  - The Gaussian-with-known-variance pairing gives the precision-addition
    rule implemented in `normalPosterior`.
- Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction*
  (MIT Press, 2022) — the probabilistic/Bayesian framing of ML,
  including conjugate Bayesian updating and naive Bayes as a
  generative classifier. Publisher page:
  <https://mitpress.mit.edu/9780262046824/probabilistic-machine-learning/>
  - Murphy's treatment is the reason this lab presents naive Bayes and
    calibration scoring as one story: a generative classifier outputs
    a posterior, and a posterior is a claim that can be scored.

## 2. Base-rate fallacy and natural frequencies

- Gerd Gigerenzer and Ulrich Hoffrage, "How to Improve Bayesian
  Reasoning without Instruction: Frequency Formats", *Psychological
  Review* 102(4), 684–704 (1995). Summaries consulted:
  <https://www.simplypsychology.org/base-rate-fallacy.html> and
  <https://statisticalsolutions.org/blog/the-test-result-that-fooled-the-doctors>
  - The mammography-style problem (1% prevalence, ~80% sensitivity,
    ~9.6% false-positive rate, correct posterior ≈ 8%, most physicians
    answering far higher) is the template for `src/diagnostic.ts`,
    with this lab's own hand-checkable numbers (1%, 99%, 95% → 1/6).
  - Their finding that natural frequencies ("99 of 10,000 … 495 of
    10,000 …") sharply improve Bayesian answers over percentages is
    why `diagnosticTest` always returns expected counts next to PPV/NPV.

## 3. Brier score and calibration

- Glenn W. Brier's 1950 proper scoring rule for probabilistic
  forecasts, as summarized at <https://en.wikipedia.org/wiki/Brier_score>:
  BS = (1/N) sum (f_t - o_t)^2, lower is better, 0.25 for always
  forecasting 0.5 on binary outcomes.
  - The same source's caveat is honored in `src/calibration.ts`:
    Brier mixes calibration with sharpness, so the lab also ships
    calibration bins and ECE instead of treating Brier alone as a
    calibration proof.

## What was derived, not copied

All code is original. The log-odds sequential updater, the Lanczos
log-gamma used for the Beta density, the log-sum-exp normalization in
naive Bayes, and the seeded mulberry32/Box-Muller data generation were
written for this lab. Hand-checkable anchors (medical-test PPV = 1/6;
Beta(2,2) + 7S/3F → Beta(9,5), mean 9/14) are derived in the test
comments so they can be verified with pencil arithmetic.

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
