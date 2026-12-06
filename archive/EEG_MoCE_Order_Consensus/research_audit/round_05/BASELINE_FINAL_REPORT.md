# Corrected B0 · seed 42

All 42 participants were tested once, across 4,200 speaking trials. Participant means weight each person equally. Fold means weight each fold equally after pooling its predictions. SD is the sample standard deviation over the indicated unit.

| Phase | Metric | Participant mean ± SD | Fold mean ± SD |
|---|---|---:|---:|
| pre | Balanced accuracy | 48.76% ± 17.70 | 48.83% ± 7.72 |
| pre | Macro-F1 | 41.98% ± 20.31 | 46.16% ± 10.18 |
| post | Balanced accuracy | 76.62% ± 9.69 | 76.76% ± 3.97 |
| post | Macro-F1 | 75.71% ± 10.54 | 76.38% ± 4.20 |

Training consumed 9.95 GPU-hours. Each fold started with a fresh model. Pre-adaptation inference uses training-side statistics. Post-adaptation uses each participant’s entire unlabeled batch to refit normalization. This is a single-seed B0 evaluation. Historical visual and numeric input protocols differ. The novel-attention development participants overlap other outer folds. This study measures the prespecified baseline alone.
