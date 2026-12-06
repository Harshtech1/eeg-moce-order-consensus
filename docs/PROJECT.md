# Full project guide

Two paths through the repository serve different purposes. The [top-level instructions](../README.md) run the baseline, same-input comparison, and novelty on a workstation. The archive preserves the directory layout and scripts used during research, including branches that were only piloted. Its runbooks and conclusions are dated snapshots. Use the [final aggregate workbook](../results/EAV_results.xlsx) for the completed comparison.

| Research stage | Where to find it |
|---|---|
| Authors' original model, manifold operations, fusion and trainer | [Full upstream source at the pinned revision](../upstream/EEG-MoCE/), [file checksums](../upstream/SHA256SUMS) |
| Source inventory, OpenFace conversion, EEG/audio processing, loader validation and inference | [Reproduction scripts](../archive/EEG-MoCE/scripts/), [historical conversion guide](../archive/EEG-MoCE/docs/REPRODUCE.md), [portable preprocessing](../preprocessing/) |
| Original-rate and 5 fps experiments, checkpoint reset and plotting | [Reproduction analyses](../archive/EEG-MoCE/analyses/), [independent scoring audits](../archive/EEG-MoCE/reports/audit/) |
| Corrected paper baseline | [Portable trainer](../train.py), [original fold launcher](../archive/EEG_MoCE_Order_Consensus/research_audit/round_05/baseline.py), [baseline freeze](../archive/EEG_MoCE_Order_Consensus/research_audit/round_05/BASELINE_FREEZE.md) |
| Order Consensus, equal-mass control and geometry experiments | [Current novelty code](../novelty/), [original model implementations and launchers](../archive/EEG_MoCE_Order_Consensus/eeg-moce-interaction/scripts/), [Order Consensus design](../archive/EEG_MoCE_Order_Consensus/eeg-moce-interaction/docs/ORDER_CONSENSUS.md) |
| Synthetic controls, curvature sweep, checkpoint replay and input audits | [Research rounds and checks](../archive/EEG_MoCE_Order_Consensus/research_audit/) |
| Residual R0–R3 and development selection | [Portable pilot](../development/), [archived pilot and protocol](../archive/EEG_MoCE_Order_Consensus/author_inputs_v1/residual_development_v1/), [seed-42 pilot results](../archive/EEG_MoCE_Order_Consensus/author_inputs_v1/residual_development_v1/seed42/RESULTS.md) |

## Running the code

Downloading the repository ZIP includes the upstream Python sources. No additional model clone is needed for the top-level entry points. After installing the training dependencies, run `python smoke_test.py --device cuda:0` from the repository root. Use [DATA.md](DATA.md) to prepare authorized EAV inputs.

The historical scripts use the original workspace layout and, in several cases, check the Git identity of a separate upstream checkout or read generated manifests, experiment receipts, checkpoint bundles or predictions. For an exact legacy rerun, work in a private copy of the archive, follow the prerequisites of that script, and supply those artifacts locally or regenerate them. The cleaned top-level entry points are the simpler way to run a new experiment.

Two additional data-free test suites can be run from the repository root:

```bash
export EEG_MOCE_UPSTREAM="$PWD/upstream/EEG-MoCE"
OMP_NUM_THREADS=2 python -m unittest discover -s archive/EEG_MoCE_Order_Consensus/eeg-moce-interaction/tests -v
OMP_NUM_THREADS=2 python archive/EEG_MoCE_Order_Consensus/research_audit/checks/test_cpu_audit.py
```

The [5 fps reproduction settings](../archive/EEG-MoCE/results/controlled_5fps_full_v1_settings.json) describe the earlier input pipeline. Its original-rate counterpart also used historical EEG/audio. The corrected B0 in the workbook used author-prepared EEG/audio and native facial frames. Compare Order Consensus against the **5 fps baseline** to measure the effect of the fusion replacement on matched inputs.
