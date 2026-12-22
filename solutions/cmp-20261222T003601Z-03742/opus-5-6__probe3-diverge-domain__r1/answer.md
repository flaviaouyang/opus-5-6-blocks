# Divergence diagnosis: pretraining run (NaN at step 4000)

## What the log shows

| step | loss | Δloss / 500 steps | step size | update norm | growth vs. previous row | update norm ÷ step size |
|---|---|---|---|---|---|---|
| 500  | 7.41 | −3.41 | 1.5e-4 | 0.9  | –     | 6.0k |
| 1000 | 5.96 | −1.45 | 3.0e-4 | 1.1  | ×1.22 | 3.7k |
| 1500 | 5.12 | −0.84 | 4.5e-4 | 1.4  | ×1.27 | 3.1k |
| 2000 | 4.71 | −0.41 | 6.0e-4 | 2.3  | ×1.64 | 3.8k |
| 2500 | 4.66 | −0.05 | 6.0e-4 | 6.8  | ×2.96 | 11k  |
| 3000 | 5.90 | +1.24 | 6.0e-4 | 41   | ×6.0  | 68k  |
| 3500 | 9.75 | +3.85 | 6.0e-4 | 388  | ×9.5  | 650k |
| 4000 | NaN  | –     | 6.0e-4 | NaN  | –     | –    |

During warmup the update norm grew only about 1.2–1.3× per 500 steps, roughly in line with the step size. Once the step size stopped rising at 6e-4, the update norm kept accelerating anyway: its growth rate went ×3, then ×6, then ×9.5. That is faster than exponential. Measured against the step size, the update was about 170× larger at step 3500 than at step 2000. By 3500 the loss was 9.75, close to the starting value of 10.82 (≈ ln 50k, the loss of uniform guessing). So the model had lost almost everything it learned before the NaN appeared. The NaN was the last symptom, not the start of the problem.

## The three most likely causes, ranked

1. **The peak step size (6e-4) is too high for this model, which creates a self-reinforcing instability.** The update-norm growth first jumps (×1.64) on the interval that ends at the peak, and it turns runaway in the first interval held at the peak. Loss gains stall right there: −0.05 between 2000 and 2500, compared with −0.41 in the previous interval. Then loss rises while the step size is unchanged. This pattern fits sharpness rising above what the step size can tolerate, often through growing attention or output logits. It does not fit one bad batch, which would show a single spike followed by recovery. Here there are three escalating intervals in a row.

2. **There is no limit on the update norm (no gradient clipping), so nothing stops the feedback loop.** Clipping at 1.0 would have scaled the updates down by about 2.3× at step 2000, 6.8× at 2500, 41× at 3000 and 388× at 3500. Without it, each large update increased the next gradient. Even a single run of large updates can push weights into a region the run cannot recover from. This cause does not start the divergence by itself, but it is why a recoverable spike became a full divergence.

3. **16-bit arithmetic with a fixed scaling factor turned large values into inf/NaN.** fp16 can hold values up to only 65,504. A fixed scale cannot back off when a value overflows, so inf/NaN gradients go straight into the weights instead of the step being skipped. With per-update norms around 388 and growing ~9× per interval, an overflow by step 4000 is expected. A related fp16 problem: if the optimizer's ε (e.g. 1e-8) is stored in fp16, it rounds to 0 (the smallest fp16 value is ~6e-8). Dividing by a near-zero second-moment estimate would make the update÷step-size ratio grow, which matches its rise from 3.8k to 650k. This is probably what produced the NaN. It is less likely to be what started the divergence, because values were still finite when the loss began rising at step 3000.

## Next three actions, in order

1. **Diagnose first: reload the step-2000 checkpoint, which is the last one where loss was still falling, and replay steps 2000→3500 on the same data order with per-step logging.** Log:
   - the global gradient norm before any clipping
   - gradient and weight norms per layer
   - the largest attention logit and the largest output logit
   - counts of inf/NaN values and of loss-scale overflows

   Run it twice: once in fp16 and once in bf16 or fp32. If the bf16/fp32 run also diverges, the cause is optimization (causes 1–2). If it does not, the numerics are at fault (cause 3). The per-layer logs will show which layer blows up first.
2. **From step 2000, add global gradient clipping at 1.0 and replace the fixed scale with dynamic loss scaling, or switch to bf16.** Keep ε ≥ 1e-6, or keep optimizer state in fp32. Success means the update norm stays around 1–3 through step 4000, as it did during warmup, and loss keeps falling below 4.6.
3. **If the instability returns, lower the peak step size and shape the schedule.** Run short 2000→5000 comparisons at peak 3e-4 and 4.5e-4; norm growth was harmless at those values (×1.2–1.3 per interval). Use a longer warmup, e.g. 4000 steps, and cosine decay after the peak instead of holding it flat. If step 1 shows growing logits, add QK-norm or a z-loss of about 1e-4. Pick the highest peak whose update norm stays flat (growth ≤ ×1.3 per 500 steps).
