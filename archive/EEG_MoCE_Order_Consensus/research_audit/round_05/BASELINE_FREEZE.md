# Corrected B0 baseline freeze

Frozen on 2026-12-05 after all ten seed-42 outer folds completed with hash-verified completion receipts.

The following baseline namespace is now the immutable comparison reference:

`author_inputs_v1/baseline_corrected_seed42/`

It contains all 42 held-out participants and 4,200 held-out trials. The participant-mean results are:

| Phase | Balanced accuracy | Macro-F1 |
|---|---:|---:|
| Pre-adaptation | 48.76% ± 17.70 | 41.98% ± 20.31 |
| Post-adaptation | 76.62% ± 9.69 | 75.71% ± 10.54 |

No novelty model may overwrite this namespace. All future attention experiments must use a separate output directory and the same frozen outer-fold manifests. The complete fold receipts, predictions, checkpoints, and aggregate results are the source of truth for comparisons.

Protocol details and caveats are recorded in `BASELINE_TRAINING_CONFIG.md` and `BASELINE_FINAL_REPORT.md`.
