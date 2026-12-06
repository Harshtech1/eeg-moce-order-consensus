# EEG-MoCE reproduction and Order Consensus

A research handoff for testing multimodal emotion recognition on EAV. The classifier uses EEG, audio and facial action units. The proposed Order Consensus module replaces the two cross-modal attention layers in Runhe Zhou and colleagues’ EEG-MoCE. It moves extra attention toward latent states when both orders of the other two modalities agree on the direction of the update.

**For a first review**, compare the [authors’ baseline network](upstream/EEG-MoCE/nets/HMultimodalNet.py) with [our Order Consensus implementation](novelty/order_consensus_attention.py), then run the synthetic GPU test below. It exercises the full model with invented signals and requires no dataset. The real-data experiment and the paper reproduction use different input protocols.

**Full project:** [Source and experiment guide](docs/PROJECT.md) · [Original reproduction pipeline](archive/EEG-MoCE/) · [Research experiments and diagnostics](archive/EEG_MoCE_Order_Consensus/) · [Results workbook with charts](results/EAV_results.xlsx).

| Question | Model / inputs | Post-adaptation balanced accuracy | Post-adaptation macro-F1 |
|---|---|---:|---:|
| Published EAV result, Table 4 | Zhou et al., EEG-MoCE | 75.88% | 75.47% |
| Our paper reproduction | Corrected B0, author EEG/audio, native facial frames | 76.62% | 75.71% |
| Same-input control for novelty | Original architecture, historical 5 fps pipeline | 76.67% | 75.87% |
| Our novelty | Order Consensus, historical 5 fps pipeline | 72.19% | 71.28% |

Local scores give equal weight to 42 participants across ten held-out folds, seed 42. Order Consensus used 95,627 trainable parameters versus 186,702. On the same inputs it lost 4.59 percentage points of post-adaptation macro-F1. Before adaptation the corresponding scores were 40.38% and 45.80%. The corrected B0 result closely reproduces the published means, with differences in EEG normalization and inner splitting. The published comparison uses native frames according to the first author's clarification.

## 1. Set up on a Linux GPU workstation

Start in the folder containing this README. Use Git, Python 3.11 with venv support, a working NVIDIA driver, and a CUDA-enabled PyTorch wheel compatible with the GPU. The recorded machine used a GB10, Python 3.11.15 and PyTorch 2.11.0+cu130. For other architectures, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Create the environment first, then run the install command from the selector inside it.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# Example for a Linux machine supporting the corresponding CUDA 13.0 wheels:
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python smoke_test.py --device cuda:0
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

The smoke test checks both attention layers for gradients, takes an optimizer step, and prints the parameter count. Use `--device cpu` for a CPU demonstration. An existing **clean checkout at the same commit** can be selected with `EEG_MOCE_UPSTREAM`. Full EAV training uses float64 and loads the complete dataset into host RAM; the largest observed novelty training allocation was approximately 6.7 GiB on the GPU, with additional reserved memory and runtime overhead. A small smoke test passing does not size the full workload.

## 2. Supply local EAV inputs

Use the professor's authorized EAV copy on the office machine. Training loads locally generated NumPy dictionary files with pickle enabled; use trusted files. See [the input and preprocessing guide](docs/DATA.md) to build the historical 5 fps inputs from raw EEG, WAV and MP4 files or prepare the native inputs for corrected B0. Set these variables to the directories containing the three modality folders:

```bash
FIVE=/path/to/private/controlled_5fps
NATIVE=/path/to/private/author_native
python train.py --model order_consensus --data "$FIVE" --check-only
```

The preflight checks 100 aligned trials for each of 42 participants, finite values, class meanings, shapes and facial timestamps. Each trained fold verifies its exact held-out trial keys against the original experiment.

## 3. Reproduce the novelty experiment

```bash
# First real fold, with the original epoch budget.
python -u train.py --model order_consensus --data "$FIVE" --fold 0 --device cuda:0
# Continue through the remaining folds. Completed folds are checksum-verified and skipped.
python -u train.py --model order_consensus --data "$FIVE" --fold all --device cuda:0
# Same inputs, original fusion. Run sequentially on a single GPU.
python -u train.py --model baseline_5fps --data "$FIVE" --fold all --device cuda:0
python score.py runs/order_consensus/seed42 --compare runs/baseline_5fps/seed42
```

The terminal prints the active fold’s `run.log` path. Use `tail -f` on that file for epoch progress. Checkpoints, predictions, summaries and integrity receipts appear in `runs/<model>/seed42/fold_XX/`. An interruption restarts only the unfinished fold; its previous attempt log remains in a hidden directory. Use `--output /path/to/private/runs` to place results elsewhere. On the GB10, the completed novelty run took 7.26 hours summed over successful folds. Office GPU runtime will vary.

## 4. Reproduce the corrected baseline or examine development controls

```bash
python -u train.py --model corrected_b0 --data "$NATIVE" --fold all --device cuda:0
python score.py runs/corrected_b0/seed42
# Optional author-input pilot with 30 training and 7 development participants.
python -m development.pilot "$NATIVE" runs/pilot_R3 --mode R3 --seed 42
```

The pilot accepts `upstream`, `order_consensus`, `matched_mass` and `R0`–`R3`. It excludes the five reserved fold-zero participants. R3 is a separate residual model. The full-run launcher also supports `matched_mass` on the 5 fps inputs for a future equal-parameter control. The table above contains the completed full experiments only.

## Where to look in the code

| File | Purpose |
|---|---|
| [novelty/order_consensus_attention.py](novelty/order_consensus_attention.py) | `path_attention` defines the two ordering rules. `install_interaction_attention` installs them in the original model. |
| [training/fold.py](training/fold.py) | Multimodal loader, subject split, optimizer, early stopping, best checkpoint and adaptation. |
| [train.py](train.py) | GPU entry point, experiment configuration and fold-level resume. |
| [training/inputs.py](training/inputs.py) | Data validation, class ordering and test-fold verification. |
| [preprocessing/prepare_5fps.py](preprocessing/prepare_5fps.py) | Local raw-to-feature builder for the novelty and same-input baseline. |
| [score.py](score.py) | Participant-level balanced accuracy and macro-F1 before and after adaptation. |
| [development/pilot.py](development/pilot.py), [novelty/residual.py](novelty/residual.py) | Development-split trainer and alternative residual attention modules. |
| [tests/](tests/), [smoke_test.py](smoke_test.py) | Mathematical checks, host-model integration and a data-free GPU example. |

## Attribution and sharing

EEG-MoCE: Runhe Zhou et al., [ICML 2026 paper](https://proceedings.mlr.press/v306/zhou26w.html) and [original repository](https://github.com/zhourunhe/EEG-MoCE). The bundled baseline is the tracked upstream tree at commit `abf2a7ebc82ca0b86cced7914706865262e0ac42`, with the [CBCR non-commercial license](licenses/UPSTREAM-CBCR.txt). EAV: Lee et al., [dataset publication](https://doi.org/10.1038/s41597-024-03838-4) and [official v3 access page](https://doi.org/10.5281/zenodo.13799131). OpenFace and its model files are obtained separately under their applicable terms.

Researchers obtain EAV and the separately supplied native preprocessing utilities through their authorized channels. The public workbook contains aggregate results. Keep participant data, derived features, trained checkpoints, trial-level results, local environments and private correspondence in the authorized research workspace.
