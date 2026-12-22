# Bottleneck diagnosis: seismic inversion solver

## Diagnosis

**The bottleneck is the host-side input pipeline. The accelerator is waiting for data.**

| Phase | ms | Share of 950 ms |
|---|---:|---:|
| Input loading and preprocessing | 410 | 43% |
| Transfer to accelerator | 35 | 4% |
| Forward | 180 | 19% |
| Adjoint | 260 | 27% |
| Parameter update | 40 | 4% |
| Logging | 25 | 3% |

- **Utilization matches a stall.** Forward + adjoint + update is 480 ms, or 51% of the iteration, close to the measured 48% (about 456 ms busy). The device is idle for most of the remaining time, and input accounts for 410 ms of it.
- **The likely cause is CPU contention.** Sixteen workers doing decompression share 8 cores with the main process. Network file system reads could also be the limit; the phase timings alone cannot separate the two.
- **The loader is probably short of throughput, not just badly scheduled.** If the workers already prefetch in the background, the 410 ms is what remains *after* overlap, so the loader delivers only one batch per 950 ms. It must reach one per 540 ms (1.8x faster) to remove the stall. Until then, faster compute or transfer just lengthens the wait and gains almost nothing.

## Changes, in order

Speed-ups are estimates. The 540 ms and 480 ms floors come from the timings; the other ranges are my judgment.

| # | Change | Iteration time after it | Step gain | Cumulative |
|---|---|---:|---:|---:|
| 1 | Cache decompressed inputs locally | 540-580 ms | 1.6-1.8x | 1.6-1.8x |
| 2 | Tune workers; make transfer and logging asynchronous | 480-520 ms | about 1.1x | 1.8-2.0x |
| 3 | Cut forward and adjoint time by 20-30% | 350-430 ms | 1.2-1.4x | 2.2-2.7x |

**1. Cache decompressed, preprocessed inputs on local NVMe or in RAM.** An inversion normally revisits the same shot gathers, so the read and decompression can be paid once instead of every iteration. The ceiling is 950/540 = 1.76x. Cache before any step that varies per iteration, such as random source encoding. If the data does not fit, or shots are rarely revisited, re-encode to a faster codec (such as LZ4) or decompress on the accelerator.

**2. Tune the workers and overlap the small serial phases.** Sweep 4, 6, 8, 12 and 16 workers with one decompression thread each; I would expect 6-8 to be best if the work is CPU-bound. Prefetch 2-3 batches into pinned memory, copy asynchronously, and log from a background thread or every N iterations. Hiding transfer (35 ms) and logging (25 ms) takes 540 ms to 480 ms. Worker tuning is cheap, so try it first even though its expected gain on its own is smaller (perhaps 0-15%).

**3. Optimize the forward and adjoint kernels.** At 440 ms combined, they dominate once input is fixed. Start with the adjoint, which costs 1.44x the forward: check for wavefield recomputation from checkpointing, or wavefield storage traffic. Then try reduced precision, validating it with the adjoint dot-product test and the misfit curve. Done today, this would give at most 1.10-1.16x, and close to nothing if the loader is throughput-limited. At 350 ms per iteration, the loader must run 2.7x faster than now.

## What to measure before changing anything

1. **Decisive test: remove the loader.** Replay one preprocessed batch already in host RAM for about 200 iterations. The diagnosis predicts about 540 ms per iteration and about 84% utilization (456/540). If the time stays near 950 ms, the diagnosis is wrong.
2. **Validate the timers.** Synchronize the device at phase boundaries, since asynchronous dispatch can charge compute time to the wrong phase. Confirm on a profiler trace that device idle gaps line up with the input wait.
3. **Check overlap.** Log the prefetch queue depth at each request. Near zero means the loader is too slow. If loading turns out to be synchronous, prefetching alone could recover most of the 410 ms, and change 2 moves to first place.
4. **Split the loader time** per worker into read, decompress, preprocess and queue wait. At the same time record per-core CPU use, run-queue length, context switches (`pidstat -w`, `vmstat`) and file system throughput and latency (`nfsiostat`).

| Observation | Meaning | Action |
|---|---|---|
| Cores near 100%, run queue above 8, decompression dominates | CPU-bound | Cache decompressed data; fewer workers |
| Cores mostly idle, read time dominates | Network storage-bound | Local copy matters most, even if still compressed; cutting workers may hurt |
| Fewer workers are as fast or faster | Oversubscription confirmed | Keep the lower count |

Run each test for at least 200 iterations after warm-up, and compare median and p95 as well as the mean: a 410 ms average could hide occasional multi-second file system stalls. Note whether the page cache is warm, because a warm cache hides network cost.
