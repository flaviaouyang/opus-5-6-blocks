# Divergence diagnosis: pretraining run (NaN at step 4000)

## What the log shows

| step | loss | step size | update norm | update-norm growth per 500 steps | update norm / step size |
|---|---|---|---|---|---|
| 500 | 7.41 | 1.5e-4 | 0.9 | n/a | 6.0k |
| 1000 | 5.96 | 3.0e-4 | 1.1 | ×1.22 | 3.7k |
| 1500 | 5.12 | 4.5e-4 | 1.4 | ×1.27 | 3.1k |
| 2000 | 4.71 | 6.0e-4 | 2.3 | ×1.64 | 3.8k |
| 2500 | 4.66 | 6.0e-4 | 6.8 | ×3.0 | 11.3k |
| 3000 | 5.90 | 6.0e-4 | 41 | ×6.0 | 68k |
| 3500 | 9.75 | 6.0e-4 | 388 | ×9.5 | 647k |
| 4000 | NaN | 6.0e-4 | NaN | n/a | n/a |

During warmup the update norm stayed roughly in proportion to the step size, at about 3–6k × step size. Once the step size stopped changing at 6e-4, the update norm grew 170× in 1500 steps (2.3 → 388), and the growth rate itself increased (×3, then ×6, then ×9.5). That is a self-reinforcing feedback loop, not random noise. The loss improved by only 0.05 between steps 2000 and 2500, while the update norm tripled. After that the loss rose. The initial loss of 10.82 is about ln(50k), which is what a uniform guess over a vocabulary of roughly 50k tokens gives. By step 3500 the loss was 9.75, so the model had lost about 85% of what it learned before step 2000 (6.11 nats gained, then 5.09 lost) before the NaN appeared.

## Ranked likely causes

**1. The peak step size of 6e-4 is above the stability limit for this model and setup (the root cause).**
Evidence: the instability starts exactly when the step size reaches its peak. The first sign is already in the last warmup interval: the update norm grew 64% between steps 1500 and 2000, against 22% and 27% in the two intervals before. All growth after step 2000 happens at a constant step size, so no change in the schedule can explain it. The loss levelling off at 4.66 while the update norm tripled matches the classic pattern of oscillation across a sharp valley that then escalates. A common way this happens in transformers is attention-logit or output-logit growth: larger weights give sharper softmaxes, which give larger gradients, which give larger updates.

**2. There is no limit on the update or gradient norm, so nothing breaks the feedback loop (the amplifier).**
Evidence: the update norm went from 2.3 to 388 with nothing stopping it. Clipping at 1.0 would have capped the step-2500 update at about 15% of its actual size and the step-3500 update at about 0.26%. The ×3/×6/×9.5 acceleration is what an unclipped positive-feedback system looks like. A clip would most likely have produced a few loss spikes followed by recovery, not a divergence.

**3. 16-bit floats with a fixed scaling factor turned the blow-up into NaN (the immediate trigger of the crash).**
Evidence: the step-3000 and step-3500 values were still finite even though the loss was getting worse, so the divergence started in finite arithmetic. The NaN comes later. With the largest fp16 value at 65504 and a fixed scale S, scaled gradients overflow once a gradient exceeds 65504/S. That threshold is 64 for S = 1024 and 1 for S = 65536, which the 41 → 388 trajectory easily passes. A fixed scale also never skips inf/NaN steps and never backs off. Silent overflow in activations or attention logits may also have produced bad gradients before step 4000, adding to cause 1.

## Next steps, in order

1. **Rerun from the step-2000 checkpoint with fine-grained logging before changing anything.** Log every 10 steps, not every 500: the global and per-layer gradient norms, the update norm, the parameter norm, the maximum attention and output logit, the number of inf/NaN values in gradients, and the loss. This shows whether the first anomaly is a gradient spike, a layer whose logits keep growing, or an fp16 overflow, and in which layer.
2. **From the same checkpoint, add global gradient clipping at 1.0 and switch to bf16, or to dynamic loss scaling that skips inf steps.** Run to step 4000. Success criterion: the update norm stays at or below about 3 (that is, within about 1.5× of its warmup trend), and the loss keeps falling below 4.66. This change is standard, cheap and has no real downside.
3. **If it is still unstable, lower the peak step size to 3e-4–4.5e-4.** 4.5e-4 was the last setting where updates stayed in proportion. Also consider a longer warmup (about 4000 steps), a decay schedule instead of a constant step size, and QK-norm or z-loss to stop logits from growing. Restart from the step-1500 checkpoint so the comparison is like for like.
