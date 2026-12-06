# EEG-MoCE with order-consensus attention

This archive describes the early experiments. The [current project guide](../../../README.md) covers the corrected baseline and completed Order Consensus comparison.

The new fusion operator learns how audio and face change an EEG query in both processing orders, and transfers state attention only for changes supported by both orders. The rule applies to every query modality and replaces both cross-modal attention layers. Start with the [method, novelty comparison, tests and training commands](docs/ORDER_CONSENSUS.md). The previous geometry experiment is also available as a comparator.

## EEG-MoCE reproduction on the EAV dataset

**Cross-subject emotion recognition from EEG, speech, and facial video**

This project independently reproduces the EAV experiment from Zhou et al. (ICML 2026) using the authors’ released EEG-MoCE implementation. We trained two conditions on the same **42 participants and 4,200 speaking trials** using **ten subject-disjoint folds per condition**. All 20 training folds passed independent audit. The study covers the EAV result in Table 4. The paper’s ISRUC and Cognitive experiments are outside its scope. [Paper and appendices](https://proceedings.mlr.press/v306/zhou26w.html)

[Historical report (LaTeX)](../../EEG-MoCE/analyses/eav_paper_protocol/FINAL_EAV_REPORT.tex) · [Reproduction guide](docs/REPRODUCE.md) · [Audited results](results/eav_vision_paired_summary.json)

## Adaptive Euclidean and Lorentz attention

The optional first-layer extension shares EEG-MoCE projections across two attention geometries and learns their mix per trial, head and query modality. Start with the [model, commands and comparison guide](docs/GEOMETRY.md). The scores below describe the archived reproduction. The extension has been tested on synthetic EAV-shaped inputs and awaits evaluation on held-out EAV trials.

## Results

| EAV condition | Folds | Epochs per fold | Total training epochs | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Original-rate released-code baseline | 10 | 72–90 | 738 | 77.57 ± 9.50% | 77.06 ± 9.69% |
| 5 fps controlled comparison | 10 | 72–73 | 721 | **76.67 ± 9.77%** | **75.87 ± 10.42%** |
| Published EEG-MoCE, Table 4 | 10 | Unreported | Unreported | 75.88 ± 8.31% | 75.47 ± 8.66% |

Project scores are post-adaptation means ± sample standard deviations across the 42 held-out participants. Both runs scheduled up to 100 epochs per fold with early-stopping patience 20. The paper reports the same schedule and leaves actual stopping epochs unreported. [Audited results](results/eav_vision_paired_summary.json) · [Paper, page 6 and Table 4](https://proceedings.mlr.press/v306/zhou26w.html)

![Balanced accuracy and macro-F1 before and after test-time adaptation for both EAV conditions](../../EEG-MoCE/analyses/eav_paper_protocol/figures/adaptation_metrics.png)

The 5 fps condition yielded **0.90 percentage points lower balanced accuracy** and **1.19 points lower macro-F1** after adaptation on the paired subjects. Both conditions use the same architecture, EEG, audio, and folds. The comparison changes video sampling before OpenFace and the resulting padding. Post-adaptation evaluation uses unlabeled inputs from each held-out subject to refit batch-normalization statistics. [Audited paired comparison](results/eav_vision_paired_summary.json)

The 5 fps scores are numerically close to Table 4. Exact replication remains unverified because the authors’ trial list, feature handling, active optimizer groups, and aggregation rule are unconfirmed. The released EAV model instantiated Adam only in our runs. [Final report and limitations](../../EEG-MoCE/analyses/eav_paper_protocol/FINAL_EAV_REPORT.tex)

## Reproduce the experiments

1. Obtain authorized access to EAV v3 and place it in the directory specified in the guide. [EAV v3 record](https://doi.org/10.5281/zenodo.13799131)
2. Check out the authors’ implementation at commit `abf2a7ebc82ca0b86cced7914706865262e0ac42` and set up the required Python, CUDA, and OpenFace tools. [Runtime and setup](docs/REPRODUCE.md)
3. Convert the data, verify the loader and subject splits, and run the two training conditions and independent audits. [Execution commands](docs/REPRODUCE.md) · [Observed training settings](results/released_code_baseline_v1_settings.json)

## Repository structure

| Directory | Contents |
|---|---|
| [`scripts/`](scripts/) | Trial inventory, preprocessing, loader validation, CUDA checks, and original-rate training |
| [`configs/`](configs/) | Baseline training configuration |
| [`analyses/eav_vision_5fps/`](analyses/eav_vision_5fps/) | 5 fps conversion, checkpoint checks, and full training |
| [`analyses/eav_checkpoint_reset/`](analyses/eav_checkpoint_reset/) | Checkpoint-only comparison of test-time model-copy policies |
| [`reports/audit/`](reports/audit/) | Independent fold audits and metric recomputation |
| [`results/`](results/) | Aggregate metrics and observed environment and training settings |
| [`analyses/eav_paper_protocol/`](analyses/eav_paper_protocol/) | Historical report and figure-generation code |

Dataset files, checkpoints, per-trial predictions, and local environments are generated or supplied in the authorized research workspace.

## Attribution

The model and loader are from the authors’ released implementation and are subject to its non-commercial CBCR terms. Cite Zhou et al. (2026) for EEG-MoCE and Lee et al. (2024) for EAV. [Upstream code](https://github.com/zhourunhe/EEG-MoCE) · [Upstream license](../../../licenses/UPSTREAM-CBCR.txt) · [EAV dataset paper](https://doi.org/10.1038/s41597-024-03838-4)
