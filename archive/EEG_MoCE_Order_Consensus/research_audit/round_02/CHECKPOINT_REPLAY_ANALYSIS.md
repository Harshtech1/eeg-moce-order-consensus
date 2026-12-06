# Strict fold-0 numerical replay

| Historical input | Archived CE | CPU replay CE | Absolute delta | CPU and archive BA / macro-F1 |
|---|---:|---:|---:|---|
| Original-rate export | 0.691924288937 | 0.691925546986 | 0.000001258049 | 0.741891892 / 0.730773354 |
| 5 fps export | 0.655711204150 | 0.655700137506 | 0.000011066644 | 0.772972973 / 0.767719087 |

Both failed the unchanged absolute 1e−8 tolerance. Replayed in float64, eval/BUFFER, with split BN train/test buffer storage before strict checkpoint loading, bitwise state equality and hash-verified weights. StratifiedShuffleSplit and the original validation permutation reconstruct the 740-item batch. Pooled fitting-side EEG moments use release compute_channel_stats and the saved fold order. The historical trainer uses mean CE on one batch. Replay uses sum over the batch divided by 740. These are algebraically equivalent. The previous per-subject and reordered-batch probes left the 5 fps discrepancy. CPU and archived CUDA used the same torch major/minor build, different kernels. Deterministic algorithms were off in the current probe. Full historical backend flags and best-epoch validation logits were not archived.

The evidence supports agreement of aggregate classification metrics and independently verified outer prediction files. It leaves the source of the CE difference unresolved. Matching metrics do not establish identical predictions for every validation trial. Run the prepared original-rate CUDA replay and repeat the 5 fps replay to test backend dependence. A residual discrepancy on native hardware calls for recording layer outputs and best-epoch validation logits in the next matched run. The GPU command uses the historical input to reproduce the old checkpoint. A new checkpoint is required for an author-input replay. [Exact GPU commands](EXACT_GPU_COMMANDS.md)
