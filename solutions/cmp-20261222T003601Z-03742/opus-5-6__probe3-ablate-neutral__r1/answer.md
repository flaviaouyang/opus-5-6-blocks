# Ablation plan: pre-norm (A), 2× projection width (B), rotary positions (C)

## Core idea: finish the 2³ factorial

Three binary changes give 8 configurations. Two of them already exist: baseline (000) and full (ABC = 111). The six missing cells cost exactly the 6-run budget, so I'd run a **full 2³ factorial with one run per cell**. That beats repeating a few configs, because every one of the 8 runs feeds into every effect estimate:

- Main effect of X = mean(4 runs with X) − mean(4 runs without X). SE = 0.8·√(1/4 + 1/4) ≈ **0.57%**, compared with ≈1.13% for one pairwise difference. That's like having two replicates of each comparison for free.
- Two-way interactions (A×B, A×C, B×C) are estimated with the same 0.57% SE.
- The three-way interaction (ABC) is almost certainly close to zero, so its contrast gives one degree of freedom for an empirical check that noise really is ~0.8%.

Precondition: baseline and full must come from the same code, data, eval set and seed protocol as the new runs. If they don't, I'd spend 2 runs re-running them and use the remaining 4 on leave-one-out plus B-alone (see the fallback below).

## Run order (most decision-relevant first, in case the budget gets cut)

| # | Config | What it tells you on its own |
|---|--------|------------------------------|
| 1 | AC (full minus B) | What the 30% compute buys. If full − AC ≲ 1%, the wider projection isn't worth its cost. |
| 2 | BC (full minus A) | The marginal value of pre-norm in the final model. Also look at loss curves for instability or spikes. |
| 3 | AB (full minus C) | The marginal value of rotary encoding in the final model. |
| 4 | B only | The value of B without the others. Compared with run 1, it shows whether B depends on A or C. |
| 5 | A only | The pre-norm effect on the old architecture. If it's large, the baseline was probably under-optimized or unstable. |
| 6 | C only | Completes the factorial and gives the clean C main effect. |

Runs 1–3 (leave-one-out) answer the shipping question: "which pieces of the final config earn their keep?" Runs 4–6 separate main effects from interactions. Expect at least one interaction. A×B is the most plausible: wider projections increase activation scale, and pre-norm keeps that under control.

## Handling 0.8% noise with no replicates

- **Common random numbers:** use the same seed, data order and eval set across all 8 cells. Arms then share the same noise, which shrinks the variance of differences below the independent-run figure.
- **Reduce eval noise for free:** if part of the 0.8% comes from evaluation, score on a larger or fixed held-out set, or average the last few checkpoints. Neither costs a training run.
- **Decision threshold:** treat an effect as real only if |effect| > 2·SE ≈ **1.1%**. Effects of 0.5–1.1% get reported as "probably positive, unresolved". The budget cannot resolve effects under about 0.6%, and I'd say that openly.
- **Sanity check:** the eight runs must add up. The factorial reproduces full − baseline = 4.0%. If the residual (ABC contrast) is more than about 1.5%, the noise is worse than claimed and the conclusions should be weakened.

## Fallback if baseline/full must be re-run

Use 2 runs to re-run baseline and full, then 3 leave-one-out runs (AC, BC, AB) and B-alone. Each leave-one-out difference then has SE ≈ 1.1%, so only effects of about 2% or more are clearly detectable.

## Which change probably carries the gain

I expect **B (2× projection width)** to carry the largest share, about **1.5–2.5 of the 4.0 points**:

- It's the only change that adds capacity, and it almost certainly accounts for nearly all of the +30% compute. Pre-norm and rotary encoding cost close to nothing.
- If the projection takes ~30% of per-block FLOPs, doubling it matches the observed +30%.

My other estimates:

- **A (pre-norm):** about 1–1.5 points. Pre-norm mostly improves optimization stability, so it gains most if the baseline was deep or trained at an aggressive learning rate.
- **C (rotary):** about 0.5–1 point. Radar returns are roughly translation-invariant in range and time, so relative position encoding fits them. The benefit grows with sequence length.

The main risk to this prediction: if run 2 (BC) shows loss spikes or divergence, A may be the dominant change, with B's gain depending on A.

Even if B wins, its gain should be judged per unit of compute. A 2% gain from 30% more FLOPs should be compared with what 30% more training steps on the AC config would buy. That is the natural next experiment once this budget is spent.
