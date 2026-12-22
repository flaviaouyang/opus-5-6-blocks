# Hyperparameter search design: 40 accelerator-days, LLM pretraining

## 1. What the numbers say

- A full run costs 5 accelerator-days (d) and a short run costs 0.5 d, so 1 full run costs the same as 10 short runs.
- A Spearman rank correlation of 0.7 is about a Pearson correlation of 0.72 (ρ = 2·sin(πρ_s/6)). Short runs therefore explain only about **half the variance** in full-run quality. They are good for ruling out bad regions but poor at choosing between good settings. Picking the single best short-run setting is not enough.
- I simulated how to split the budget. Each candidate's true full-run quality was drawn as N(0,1), the short-run score was given correlation 0.72 with it, full-run seed noise was 0.15 SD, the top *k* short-run settings were promoted, and the best full run was kept (20k trials):

| Full runs *k* | Short runs *N* | Cost (d) | E[z-score of chosen] | P(chosen in top 5%) | P(chosen = best of the N) |
|---|---|---|---|---|---|
| 1 | 70 | 35+5 | 1.70 | 0.52 | 0.26 |
| 2 | 60 | 40 | 1.93 | 0.66 | 0.40 |
| 3 | 50 | 40 | 1.99 | 0.71 | 0.50 |
| **4** | **36** | **38** | **1.96** | **0.69** | **0.61** |
| 5 | 28 | 39 | 1.90 | 0.66 | 0.69 |
| 6 | 16 | 38 | 1.72 | 0.53 | 0.79 |

  Expected quality peaks at k = 3–4 full runs and is nearly flat between them. Promoting only the top-1 short-run setting does clearly worse (E[z] about 1.5 at N = 36).
- I choose **k = 4** for three reasons:
  - Rank correlation is probably *lower* than 0.7 among the top settings, because 0.7 is an average over the whole space. That favours more full runs.
  - A fourth full run protects against a crash or loss divergence.
  - Every full run is itself a finished model, and the winner is the deliverable.

## 2. Budget split (40 d)

| Stage | Runs | Cost |
|---|---|---|
| 0. Noise floor: a sensible default setting run with 3 seeds | 3 short | 1.5 d |
| 1. Exploration: scrambled Sobol (quasi-random) design | 20 short | 10.0 d |
| 2. Refinement: Bayesian optimisation (Gaussian-process model, expected improvement) in batches of 4 | 12 short | 6.0 d |
| 2b. Re-run the 3 best short-run settings with a second seed | 3 short | 1.5 d |
| 3. Promotion: full-length runs | 4 full | 20.0 d |
| Reserve: crash restarts and reruns | — | 1.0 d |
| **Total** | **38 short + 4 full** | **19 + 20 + 1 = 40 d** |

So about 48% goes to short runs, 50% to full runs and 2% to reserve. Short runs stopped early (see §4) free up budget, and that budget goes to extra stage-2 Bayesian optimisation runs.

## 3. Search space and method

**Parameterisation.** The goal is to reduce interactions between settings and match each setting's natural scale.
- **Batch size:** log2 scale, discrete values {64, 128, 256, 512, 1024}.
- **Step size:** log-uniform. It is sampled as a base rate η₂₅₆ and scaled as η = η₂₅₆·√(B/256), clipped to [1e-5, 1e-2]. The square-root scaling (common for Adam) removes most of the step-size × batch-size ridge, so the remaining space is closer to axis-aligned.
- **Regularisation (weight decay):** uniform on [0, 0.3].
- **Ramp-up (warm-up):** uniform on [0, 5%] of the run, defined as a *fraction* of the run so it carries over from short to full runs.

**Fidelity design (this matters as much as the search method).**
- Each short run is a complete recipe compressed to 10% of the tokens: warm-up and decay are both scaled to the short horizon. It is not the first 10% of a full-length schedule.
- All settings are compared at **equal tokens**, so smaller batches get more steps.
- The metric is loss on a fixed held-out validation set, not training loss.

**Why this method.**
- *Sobol first:* 20 points in 4 dimensions give 20 distinct values per setting. That matters because step size usually dominates (the problem has low effective dimensionality), and a grid would test only about 2 values per setting. Sobol also covers the space more evenly than plain random sampling.
- *Bayesian optimisation second:* with only about 32 evaluations, a model-based method is the most sample-efficient way to use what has been learned. The Gaussian-process noise term is fixed from the stage-0 seed SD, so the model does not chase noise.
- *Rejected alternatives:*
  - Hyperband/ASHA with more fidelity levels: shorter runs than 10% would correlate even less well with full runs.
  - Population-based training: it produces a schedule rather than a reusable setting, and its population would be too small here.
  - A grid: it wastes evaluations on dimensions that matter little.

## 4. Stopping and promotion rules

**Short runs.**
- **Divergence:** kill immediately on NaN, or if loss rises above 1.5× its running minimum after warm-up.
- **Median-style stopping:** at 30% and 60% of a short run, kill it if its validation loss at equal tokens is worse than the median of completed runs at that point by more than 3σ_seed (σ_seed comes from stage 0). This is applied only after 8 runs have finished. I expect it to save 15–25% of short-run compute.
- **End of stage 2:** stop when 12 runs are used, or earlier if the largest expected improvement falls below 1σ_seed for two consecutive batches. Any leftover budget goes to stage-2b seed reruns.
- **Boundary check:** if the best region sits on the edge of a range (for example step size at 1e-2 or batch size at 1024), spend 2 short runs just outside the range before promoting anything.

**Promotion to full runs (4 slots).**
1. Rank candidates by the **Gaussian-process posterior mean**, not the raw observed loss. This shrinks lucky single-seed results and reduces the "winner's curse".
2. **Slots 1–3:** take the top 3 settings by posterior mean, with a diversity constraint. A setting is skipped if it is within 2σ_seed of an already promoted setting *and* close in parameter space (step size within a factor of 1.5, same or adjacent batch size, regularisation within 0.05, ramp-up within 1%).
3. **Slot 4, a hedge for short-run bias:** short horizons systematically favour higher step size, smaller batch, less regularisation and shorter ramp-up. The fourth slot goes to the best setting within 1.5σ of the leader that leans the other way, for example step size about 0.7× the leader's, one batch-size step larger, and regularisation about 0.1 higher.

**Full runs.**
- Run all 4 at the same time if hardware allows, with checkpoints every 10%.
- A run is killed early only on divergence that is not recovered by one rollback-and-restart (the reserve pays for this), *or* if at ≥50% of training its loss gap to the leader exceeds 2% **and** the gap has grown across three checkpoints in a row. Mid-run comparisons are biased by where each run is in its decay schedule, so this rule is deliberately conservative.
- **Final selection:** the lowest final validation loss wins. If two runs differ by less than about 2σ_seed (rescaled to the full-run loss level), the tie is broken by the downstream evaluation suite and then by training stability (fewer loss spikes, smaller gradient-norm excursions).

## 5. What to report at the end

1. **Chosen setting and the deliverable:** the 4 hyperparameter values, final validation loss, downstream evaluation scores, and stability statistics (number of loss spikes, maximum gradient norm).
2. **Full-run table:** all 4 promoted settings, with short-run rank, Gaussian-process posterior mean ± SD, full-run final loss, and full-run rank. I would say plainly that a rank correlation measured on 4 points is not informative. I would also report whether the hedge setting beat the short-run favourite, which directly tests the short-run bias.
3. **Noise floor:** short-run σ_seed from stage 0 and 2b, and a statement that full-run differences smaller than about 2σ cannot be told apart. There are no full-run seed replicates, which is a stated limitation.
4. **Sensitivity:** an importance breakdown (functional ANOVA) of the fitted Gaussian process, a 1-D plot of the predicted effect of each setting, and the width of the "within 0.5% of best loss" range for each setting (for example the step-size range). This tells future runs which settings can be fixed and which need re-tuning when scaling up.
5. **Short-to-full shift:** how the optimum moved between short and full runs for each setting (for example "best step size was 1.4× lower at full length"), so future searches can correct for it.
6. **Budget accounting:** accelerator-days actually spent per stage, the number of runs stopped early and the compute saved, and crashes and restarts.
7. **Confidence statement:** under the simulation assumptions, this design picks a setting in the top 5% of the explored space with probability about 0.7, compared with about 0.5 for "promote the best short run only". Hyperparameters that ended near a range boundary are flagged for the next search.
