# Search design: tuning 4 data-assimilation settings on 40 accelerator-days

## 1. Budget split

| Stage | Runs | Cost each | Total |
|---|---|---|---|
| A. Short-run screening (10% length) | 30 | 0.5 d | 15 d |
| B. Full-run confirmation of the top 4 | 4 | 5 d | 20 d |
| C. Reserve full run (used by a rule, see §4) | 1 | 5 d | 5 d |
| **Total** | | | **40 d** |

Why about 15/25: full runs are 10× the cost but are the only ground truth. A rank correlation of 0.7 is useful but noisy. I simulated this with a bivariate-normal model (Spearman 0.7 ≈ Pearson 0.72, 40k trials, full-run scores assumed noise-free) to see what promoting the top *k* of *n* short runs buys:

| n short | k promoted | P(true best of n is promoted) | P(winner is in true top 3) |
|---|---|---|---|
| 30 | 3 | 0.61 | 0.89 |
| **30** | **4** | **0.69** | **0.94** |
| 30 | 5 | 0.75 | 0.96 |
| 36 | 3 | 0.58 | 0.87 |

Spending more on short runs (36 short and 3 full) is *worse*: with ρ = 0.7, the extra full-run slot is worth more than six more short runs. Promoting 5 (25 d) would leave nothing for a replicate, so I promote 4 and keep 1 full run in reserve.

## 2. Search space and method

**Parameterisation:**
- **Step size:** log10 uniform in [−5, −2].
- **Batch size:** log2 in {6,…,10}, i.e. 64–1024, powers of two only.
- **Regularization:** uniform in [0, 0.3].
- **Ramp-up:** uniform in [0, 5]% of run length.

Ramp-up is defined as a *fraction* of run length, so a short run gets 0–5% of its own (shorter) length. Step size and batch size usually interact (the best step size grows with batch size), so the surrogate model must not assume the four settings act independently.

**Method:** Bayesian optimisation seeded with quasi-random points.
- **Runs 1–16:** a scrambled Sobol design. It covers the 4-D box evenly (each 1-D slice gets 16 distinct levels), whereas a grid gives only about 2 levels per axis at this budget. Random sampling leaves gaps.
- **Runs 17–28:** a Gaussian-process BO (Matérn-5/2 kernel, a separate length-scale per setting, Expected Improvement), proposing 4 runs per batch in 3 batches so they can run in parallel. At 28 points in 4-D a GP is well-determined. It also exploits smoothness in step size and regularization, which random search ignores.
- **Runs 29–30:** seed replicates of the current short-run leader. They measure run-to-run noise σ_short, which the promotion rule needs.

I did not use pure Hyperband/ASHA. With only two fidelities and a known ρ, a fixed 2-stage successive-halving schedule is simpler and easier to audit. Multi-fidelity BO would not pay for its added complexity with only 4–5 full runs.

## 3. Short-run guard rails
- **Early-stop rule:** kill a short run early if it diverges (NaN, or analysis error > 3× the background after the ramp-up ends). That saves part of its 0.5 d, and the savings go to extra BO proposals.
- **Known short-run bias:** short runs tend to favour large step sizes, short ramp-ups and weak regularization. So among the top 4, at least one must differ from the leader by more than 0.5 decade in step size or by more than 0.1 in regularization. If none does, the 4th slot goes to the best such alternative.

## 4. Promotion and stopping rules
1. **Promote** the top 4 short runs by the validation score (e.g. analysis RMSE against held-out observations). Equivalent to "top 13%".
2. **Stop the short stage early** (and move the unused budget to the reserve) if the top short-run score has not improved by more than σ_short over the last 8 runs.
3. **Full-run early stop:** check each full run at 25%, 50% and 75% of its length. Kill it if it is worse than the best full run at the same checkpoint by more than 2σ. Freed days go to promoting candidate #5.
4. **Reserve run:**
   - If the top two full runs are within about 1.5σ_full of each other, rerun both with a new seed, splitting the time.
   - Otherwise, rerun the winner on a different period or season to check that it generalises.
5. **Final pick:** the setting with the best mean full-run score. If two settings are tied within noise, prefer the more conservative one (smaller step size, longer ramp-up).

## 5. What I would report
- The chosen setting and its full-run score with an uncertainty band (seed spread), compared against the current operational default.
- All 30 short and 4–5 full results in one table: settings, score, cost and stop reason.
- The *observed* short-vs-full rank correlation on the promoted runs. If it is well below 0.7, flag that the screening was unreliable.
- The GP length-scales or sensitivity: which settings matter. Typically step size is the most important, then the step size × batch size interaction, with ramp-up the least sensitive.
- Plots of score versus each setting, and whether the optimum sits at a bound (for example, step size near 1e-2 or regularization near 0). An optimum at a bound means the range should be widened in a follow-up.
- The accelerator-days actually spent versus the 40-day plan, and the estimated chance (≈ 0.9 from the simulation) that the pick is within the true top 3 of the configurations sampled.
