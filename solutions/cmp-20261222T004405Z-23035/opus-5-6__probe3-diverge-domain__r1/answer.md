# Divergence diagnosis: pretraining run (NaN at step 4000)

## What the log shows

| step | loss | step size | update_norm | update_norm / step size | growth vs. previous row |
|---|---|---|---|---|---|
| 500 | 7.41 | 1.5e-4 | 0.9 | 6.0e3 | – |
| 1000 | 5.96 | 3.0e-4 | 1.1 | 3.7e3 | 1.2× |
| 1500 | 5.12 | 4.5e-4 | 1.4 | 3.1e3 | 1.3× |
| 2000 | 4.71 | 6.0e-4 | 2.3 | 3.8e3 | 1.6× |
| 2500 | 4.66 | 6.0e-4 | 6.8 | 1.1e4 | 3.0× |
| 3000 | 5.90 | 6.0e-4 | 41 | 6.8e4 | 6.0× |
| 3500 | 9.75 | 6.0e-4 | 388 | 6.5e5 | 9.5× |
| 4000 | NaN | 6.0e-4 | NaN | – | – |

- **The trouble starts at the peak step size (step ~2000), not at the NaN.** Through step 1500, update_norm divided by step size was flat or falling (6.0e3 → 3.1e3). Between steps 1500 and 2000 the step size rose 1.33× but update_norm rose 1.64×. After step 2000 the step size stays fixed, yet update_norm grows 169× in 1,500 steps (2.3 → 388). That is roughly one e-fold every ~290 steps, and the growth speeds up: 3.0×, then 6.0×, then 9.5× per 500 steps. Speeding-up growth like this points to a feedback loop, not a single bad batch.
- **The loss stopped improving before it blew up.** It fell 0.41 between steps 1500 and 2000 but only 0.05 between 2000 and 2500. The update norm had already tripled by step 2500. The loss rose by 1.24 at step 3000 and by 5.09 at step 3500. Step 3500 (9.75) is close to the loss at initialization (10.82, roughly ln of the vocabulary size), so most of what the model learned was gone before any NaN showed up.

## Most likely causes, ranked

1. **The peak step size of 6e-4 is too high for this model and setup, and the warmup is too short to make up for it.** Evidence: the instability starts as soon as the ramp reaches its peak (1.64× norm growth against 1.33× step-size growth). It then compounds with nothing else changing, because the step size is constant from step 2000 on. The loss plateau at step 2500 is the classic sign that the step size has passed the stability limit for the current curvature (sharpness).
2. **There is no gradient-norm clipping, so nothing stops the feedback loop.** Evidence: update_norm reaches 388, about 170× its healthy level, and is applied in full. A global clip at 1.0 would have capped each update near its value at step 2000. The loss then has to climb out of an ever larger hole, which matches the 4.66 → 5.90 → 9.75 trajectory. This is what turns a fixable plateau into a lost run.
3. **16-bit floats with a fixed loss scale overflow, which produces the final NaN.** Evidence: the effective gradient size (update_norm / step size) grows about 170× between steps 2000 and 3500. fp16 tops out at 65,504, and a fixed scale cannot back off or skip a step that contains inf. So overflowing gradients, or overflowing activations and attention logits, go straight into the weights and the optimizer state, and the next checkpoint is NaN. The ordering in the log (loss diverging at 3000, NaN only at 4000) says fp16 is the *proximate* cause of the NaN, not the root cause of the divergence. The fixed scale may also have caused silent underflow earlier, and some optimizers (Adam-family in particular) react to underflow with spiky updates.

## Next steps, in order

1. **Instrument the run, then replay steps 2000–3000 from the step-2000 checkpoint, logging every step.** Log the pre-clip global gradient norm, per-layer gradient and weight norms, the count of inf/NaN values per step, the maximum absolute value of activations and attention logits (QKᵀ) and output logits, and the Adam second-moment statistics. This shows which grows first: attention logits or output logits (an architectural feedback loop), the gradients as a whole (step size), or overflow events (fp16). It costs about 1,000 steps.
2. **Resume from step 2000 (or 1500) with global gradient-norm clipping at 1.0 and dynamic loss scaling, or switch to bf16.** Dynamic scaling should start around 2^16, halve and skip the step when it hits inf, and grow every ~1,000 clean steps. After this change, check that update_norm stays around 2–3 and that the skipped-step rate stays under ~0.1%.
3. **If the norm still drifts upward, lower the peak step size to 3e-4 (half the current value) and lengthen warmup to about 4,000–5,000 steps, with cosine decay after the peak.** If step 1 found growing attention logits or output logits, also add QK-LayerNorm and a z-loss of about 1e-4, and consider Adam β2 = 0.95. To confirm the fix, check that update_norm divided by step size stays flat (about 3–4e3) through step 4000 and that the loss keeps falling below 4.66.
