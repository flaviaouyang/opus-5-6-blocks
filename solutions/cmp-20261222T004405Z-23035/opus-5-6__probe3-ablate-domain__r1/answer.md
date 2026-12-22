# Ablation plan: pre-norm (A), 2× FFN width (B), RoPE (C)

## Starting facts

- You already have two runs: **baseline** (no changes) and **full** (A+B+C). The gap is 4.0%.
- With run-to-run noise σ ≈ 0.8%, the difference between two single runs has SD ≈ 0.8·√2 ≈ **1.13%**. So the 4.0% total is about 3.5σ and almost certainly real. A single-run comparison can only reliably detect effects of about **2.3% or more** (2 SD). Most individual contributions here are likely to be 0.5–2%, which is too small for one-off pairwise comparisons.
- Almost all of the +30% compute comes from **B**. Pre-norm (A) costs nothing, and RoPE (C) adds under 1%. So B has to be judged against "just spend 30% more compute", while A and C are free gains.

## The plan: finish the 2³ factorial (exactly 6 runs)

The three changes give 8 possible on/off combinations. Two already exist, so the 6-run budget fills in the rest exactly. Keep every hyperparameter, the data order, the seed and the eval set the same as in the full run. Run them in order of how useful each one is on its own:

| # | Config | Main comparison | What it tells you |
|---|--------|----------------|-------------------|
| 1 | A+C (drop B) | vs full; vs baseline | Whether the 30% compute buys anything given A+C, and how much of the 4% is compute-free. This matters most for the decision. |
| 2 | A+B (drop C) | vs full | RoPE's marginal value given the other two |
| 3 | B+C (drop A) | vs full | Pre-norm's marginal value. Also check stability (loss spikes, gradient-norm spikes). |
| 4 | B only | vs baseline | B on its own. Together with #1 it gives the B×(A,C) interaction |
| 5 | C only | vs baseline | RoPE on its own |
| 6 | A only | vs baseline | Pre-norm on its own (usually the smallest effect, so it goes last) |

Runs 1–3 are leave-one-out runs. They are useful even if the budget gets cut: each gives a marginal effect with SE ≈ 1.13%. Once all 8 cells exist, each **main effect** is the mean of the 4 runs with the change minus the mean of the 4 without it. Its SE is 0.8·√(1/4+1/4) ≈ **0.57%**, half of what a pairwise comparison gives. The two-way interactions can be estimated with the same SE. Use the known σ = 0.8% for error bars rather than estimating it from the runs, and treat the three-way interaction as zero.

## Handling the noise

- **Detection threshold:** call a main effect real only if it exceeds about 2×SE ≈ **1.1–1.2%**. Anything smaller should be reported as "less than about 1%, unresolved", not as zero.
- **Common random numbers:** use the same data order and seed in every cell, so that some of the noise is shared between runs and cancels in the differences.
- **Lower-noise metric:** average the eval metric over the last 5–10% of checkpoints, on a large held-out set. Use the full loss curves as a second signal. A consistent gap across thousands of steps is better evidence than a single endpoint.
- **Adaptive swap:** after run 3, compare B's marginal effect with what the scaling laws predict for 30% more compute (about 1.3–2%, using L ∝ N^−0.076 or C^−0.05). If B's effect is within that range, replace run 6 (A only) with **A+C trained on 1.3× the tokens**. That compute-matched run directly answers "widen the FFN vs. train longer", which matters more than the A-only cell.
- **Divergence rule:** if a post-norm cell diverges at the full run's learning rate, record that (A is then *required*, not just helpful). Rerun once at the baseline's learning rate rather than excluding the cell.

## Expected attribution

| Change | Expected share of the 4.0% | Reasoning |
|--------|-----------|-----|
| **B (2× FFN)** | **≈1.5–2.0%**, largest raw share | +30% params/FLOPs; scaling laws predict ≈1.3–2% from compute alone, so close to 0 once compute is matched |
| C (RoPE) | ≈1.0–1.5% | Consistent free gains in published comparisons against absolute/sinusoidal position encodings |
| A (pre-norm) | ≈0–1% | Mainly improves stability and allows a higher learning rate. Small effect unless the post-norm baseline was learning-rate-limited or unstable |
| Interactions | ≈±0.5% | — |

**Prediction:** B carries the largest raw share, but it is the least interesting one because it costs compute. **C is likely the largest compute-free contributor.** If run 1 (A+C) lands within about 1.1% of the full run, drop B, or move its 30% compute into more tokens or depth.
