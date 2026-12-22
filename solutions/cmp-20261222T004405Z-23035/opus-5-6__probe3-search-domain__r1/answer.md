# Hyperparameter search design: 40 accelerator-days, 4 settings

## 1. Budget split: 20 days of short runs, 20 days of full runs

| Phase | Runs | Cost (accelerator-days) |
|---|---|---|
| A. Noise check (same config, 3 seeds; 1 of these counts toward B) | 2 extra short runs | 1.0 |
| B. Space-filling exploration | 24 short runs | 12.0 |
| C. Model-guided refinement | 14 short runs | 7.0 |
| D. Full-length confirmation | 4 full runs (3 + 1 adaptive) | 20.0 |
| **Total** | 40 short + 4 full | **40.0** |

**Why 4 full runs.** I treated the short-run score and the full-run score as correlated normal variables. A Spearman correlation of 0.7 corresponds to a Pearson correlation of about 0.72. I then simulated every split that fits the budget: we pick the top *k* configs by short-run score, give each a full run, and keep the best full run. I ran 20k trials per split.

| Full runs | Short runs | Expected true quality of winner (σ above mean) | P(true best of the pool gets promoted) | P(winner is in the pool's true top 3) |
|---|---|---|---|---|
| 1 | 70 | 1.70 | 0.26 | 0.49 |
| 2 | 60 | 1.94 | 0.42 | 0.71 |
| 3 | 50 | **2.01** | 0.54 | 0.83 |
| **4** | **40** | **2.00** | **0.64** | **0.91** |
| 5 | 30 | 1.94 | 0.75 | 0.96 |
| 8 | 0 (8 random full runs) | 1.43 | – | – |

Splits with 3 or 4 full runs give almost the same expected result. I chose 4 because the simulation leaves out one real problem: short runs are **biased**, not just noisy. Short runs tend to favour higher step sizes, smaller batches (more optimizer steps for the same number of tokens) and less regularization. The ramp-up setting also changes meaning: 5% of a short run is 10× fewer steps than 5% of a full run. A 4th full run gives margin against these biases, and running it after the first three lets us correct for them (see §3). Using only short runs plus one full run is clearly worse: the expected winner drops to 1.70σ, and the true best is promoted only 26% of the time.

## 2. Search method

**Search space and parametrization**
- Step size: uniform in log₁₀ over [−5, −2].
- Batch size: log₂ in [6, 10], rounded to {64, 128, 256, 512, 1024}.
- Regularization: linear over [0, 0.3].
- Ramp-up: linear over [0%, 5%].

The token budget stays fixed for every batch size, so a larger batch means fewer steps. The surrogate model sees log step size and log batch size as separate inputs, so it can learn how they interact.

**Short-run protocol.** Each short run gets its own complete schedule: ramp-up, then decay to the end over 10% of the tokens. It is not the first 10% of a full-length schedule, because truncated schedules rank configurations worse. All runs share the same data order and the same held-out validation set. The objective is validation loss at the end of training.

**Phase A (noise).** Run one central config (step size 1e-3.5, batch 256, regularization 0.1, ramp-up 2%) with 3 seeds to estimate σ_short, the seed-to-seed noise of a short run. All "significant" thresholds below are multiples of σ_short.

**Phase B (exploration).** 24 points from a scrambled Sobol sequence. That gives about 8 points per decade of step size and every batch level about 5 times.
- I use a Sobol sequence rather than a grid. A grid of 24 points in 4D gives only about 2 values per axis, and step size probably matters much more than the other three settings.
- I use it rather than plain random sampling because it covers the space more evenly.

**Phase C (refinement).** Fit a Gaussian-process model to the Phase A/B results: Matérn-5/2 kernel, a separate length scale per setting, and an explicit noise term set to σ_short². Then propose 14 more points by expected improvement, in 2 parallel batches of 7. Batches use the "kriging believer" heuristic so the 7 points in a batch differ from each other. Bayesian optimization (BO) suits this problem: there are only 4 dimensions, the loss surface is smooth, and each evaluation is expensive. I cap BO at about 35% of the short budget on purpose. With a correlation of only 0.7, pushing hard on short-run loss would tune to quirks of short runs that do not carry over to full runs.

## 3. Stopping and promotion rules

**Stopping short runs (budget saved goes to more short runs)**
- Kill on divergence: NaN, or a loss spike that has not recovered within 2% of the run's steps.
- Kill at 50% of a short run if its loss is more than 3σ_short worse than the median completed run at the same point. This catches only clearly bad settings, such as step size 1e-5 or above 5e-3. Different schedules make mid-run comparisons unreliable otherwise.

**Stopping the search early.** If the last 8 proposals improve the best predicted short-run loss by less than 1σ_short, stop Phase C. If at least 10 short runs (5 days) are unused, turn them into a 5th full run. Otherwise use the remaining short runs to check the noise around the leading configs.

**Promotion to full runs**
- Rank configs by the GP model's **predicted** mean loss, not by each run's single noisy result.
- Promote the top 3, with a diversity rule: no two promoted configs within 0.2 decades of step size *and* at the same batch size.
- Any config that cannot be separated from the top one within 2σ_short is eligible, even if it ranks lower.

**Adaptive 4th full run.** Compare the 3 full results with their short-run ranks to see if there is a consistent shift, for example the full runs preferring a lower step size or a larger batch. Shift the next-best candidate accordingly. If there is no clear shift, promote the 4th-ranked config.

**Stopping full runs.**
- Kill on divergence that does not recover.
- Kill if, at both 30% and 60% of the run, its validation loss is more than 3× the noise worse than the best full run's loss at the same token count, and the gap is growing.

I make this rule deliberately conservative: a run with a higher step size often trails mid-run and then overtakes after the decay. Any days saved go to a second seed of the winning config.

## 4. What I would report at the end

1. **The chosen recipe.** Its full-run validation loss and downstream evals, plus a loss curve with no unresolved spikes.
2. **All 4 (or 5) full runs**, with their short-run rank, predicted loss, full-run loss and the gap from the winner. With n = 4, rank agreement is only illustrative; I would say so explicitly.
3. **The full table of 40 short runs**, and σ_short from Phase A. I would also list which top configs cannot be told apart within 2σ.
4. **Sensitivity**
   - How much each setting matters, from the GP length scales or a variance breakdown.
   - 1D plots of loss against each setting with uncertainty bands.
   - Flags for any optimum at the edge of its range. For example, if the best step size is near 1e-2 or the best ramp-up is 5%, the next search should widen that range.
5. **Short-to-full bias.** How far each setting's best value moved between short and full runs. This is the most useful lesson for the next search.
6. **Confidence.** Under the model above, the winner is the true best of the explored pool with probability about 0.64, and in its true top 3 with probability about 0.91. Main caveats:
   - These figures assume the 0.7 correlation holds in the region we search.
   - We have no seed repeat of a full run unless days were saved.
   - The ramp-up results are the least reliable to carry over from short runs.
7. **Budget accounting.** Planned vs. actual accelerator-days, runs killed and why, and where any saved budget went.
