# Ablation plan: Pre-norm (A), 2× intermediate width (B), rotary positions (C)

## Starting point
- You already have two runs: baseline `000` and full `ABC = 111`. Their difference is 4.0%. Treating 0.8% as the per-run standard deviation, a two-run difference has SE ≈ 0.8·√2 ≈ 1.13%. That puts 4.0% at about 3.5 SE, so the combined gain is real. The split between A, B and C is still unknown.
- Compute: A costs nothing (the same norms, just moved). C adds a few elementwise ops, well under 1%. So almost all of the **+30% compute comes from B**. Confirm this with a FLOP count before running anything.

## Design: complete the 2³ factorial (exactly 6 runs)
The two existing runs fill 2 of the 8 cells. The 6 runs in the budget fill the rest. All runs use the same token budget, LR schedule, data order and init seed. Fixing the seeds means some of the noise is shared and cancels when you take differences.

| Order | Run | Config | What it tells you on its own |
|---|---|---|---|
| 1 | `AC` | drop B | Is the 30% extra compute paying for itself? (vs `ABC`) |
| 2 | `BC` | drop A | Pre-norm's contribution with everything else in place |
| 3 | `AB` | drop C | Rotary's contribution with everything else in place |
| 4 | `A` | A only | A's effect on the old architecture (vs `000`) |
| 5 | `B` | B only | B's effect alone; tests the A×B interaction |
| 6 | `C` | C only | C's effect alone; tests the A×C and B×C interactions |

**Why this order:** the leave-one-out runs come first because they answer the deployment question: "can I drop something from the final model?" Run 1 targets B because it is the only change that costs anything. After run 3 you have a usable interim answer. Each leave-one-out difference vs `ABC` has SE ≈ 1.13%, so an effect of about 2.3% or more is detectable at that stage. Runs 4–6 then complete the factorial.

## Handling the noise
- **With the full factorial, each main effect is the mean of 4 runs minus the mean of 4 runs.** SE = 0.8·√(1/4+1/4) ≈ **0.57%**. Comparing single runs one at a time gives 1.13%. The factorial halves the SE without spending more runs, and it also estimates the three 2-way interactions at the same SE.
- Decision rule: treat an effect as real if |effect| > 2 SE ≈ **1.1%**. Treat it as inconclusive if it is between about 0.6% and 1.1%. Effects under 0.6% cannot be resolved with this budget. Say so in the write-up; don't report them as zero.
- Use the A×B×C interaction (expected ≈ 0) as an internal check on the noise level. If it comes out larger than about 1.5%, the noise is larger than 0.8% or something is not reproducible.
- Cut evaluation noise: use validation loss on a large held-out set as the primary metric, average the last few checkpoints, and treat downstream metrics as secondary.
- Re-check that the old `000` and `111` runs used the same code, data and seed setup. If they didn't, rerun `000` first and drop run 6 (`C`).

## Expected attribution
I expect **B to carry the largest raw share, roughly 2% of the 4%**. It is the only change that adds capacity. If the intermediate layers hold about 30% more of the non-embedding parameters, a Kaplan-style fit (L ∝ N^−0.076) predicts 1.3^−0.076 ≈ 0.98, or about 2% lower loss. My rough guesses for the rest are about 1% for C (rotary is a consistent but modest win at this scale) and 0.5–1% for A.

That 2% is mostly bought with compute, not gained from the architecture. The real question is whether B beats spending the same 30% compute on more tokens or depth. If run 1 shows B's effect at or below the scaling-law prediction (about 1.5–2%), use run 6 for a compute-matched control instead: `AC` trained on 1.3× tokens, compared against `ABC`. The factorial loses one cell, but that control is the more useful result.

**Main caveat on A:** pre-norm mostly buys stability. If the old post-norm baseline had loss spikes or needed long warmup (check its existing loss curves at no cost), A could be the largest effect, possibly 2% or more. It may also interact positively with B, because wider layers are harder to train post-norm. The learning rate was tuned for post-norm, so keeping it fixed probably understates A. A follow-up should re-tune the LR for the winning configuration.
