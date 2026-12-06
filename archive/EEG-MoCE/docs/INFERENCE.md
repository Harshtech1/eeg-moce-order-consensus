# Run a saved EEG-MoCE checkpoint

Use this guide to check inference on a new computer without retraining. The professor needs access to this repository and the privately shared checkpoint ZIP and SHA-256 sidecar. The ZIP contains all ten best checkpoints for each of the two vision conditions, with training settings and per-file hashes. The inference script checks the selected checkpoint and loads its weights in evaluation mode.

## Set up the environment

Open a terminal in your local repository. The commands below assume Linux or macOS with Python 3.11. CPU is the default device. Use the corresponding virtual environment activation command on Windows.

```bash
git clone https://github.com/zhourunhe/EEG-MoCE.git EEG-MoCE
git -C EEG-MoCE checkout --detach abf2a7ebc82ca0b86cced7914706865262e0ac42
python3.11 -m venv .venv-inference
source .venv-inference/bin/activate
```

Install PyTorch for the host and CPU or CUDA device using the official selector, then install the project dependencies. The audited host used PyTorch 2.11.0 with CUDA 13.0. Keep SciPy at the tested version for the released vendored geometry module. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements-inference.txt
python -c 'import torch; print(torch.__version__, "CUDA available:", torch.cuda.is_available())'
```

Place the ZIP and its sidecar in a private local folder, verify the archive, then extract it. The examples use `experiments/local_checkpoints/` in the clone, which Git ignores. On Linux, use the following commands from the repository root.

```bash
mkdir -p experiments/local_checkpoints
cd experiments/local_checkpoints
sha256sum -c EEG_MoCE_EAV_best_checkpoints_v1.zip.sha256
unzip -q -n EEG_MoCE_EAV_best_checkpoints_v1.zip
sha256sum -c SHA256SUMS
cd ../..
```

On macOS, use `shasum -a 256 -c` in place of `sha256sum -c`.

## First check on any supported CPU

```bash
python -B scripts/infer_eav.py --bundle experiments/local_checkpoints \
  --condition 5fps --fold 0 --synthetic
```

The model loads the fold 0 checkpoint and returns five finite scores and one predicted emotion. The synthetic tensors contain no participant data. Their predicted class has no interpretation as a human emotion. This checks the model, weights and runtime. The `--condition original` flag selects the original-rate checkpoint.

## Inference on authorized EAV data

Generate the loader-ready data locally from authorized EAV files with the reproduction guide. The released EAV loader deserializes the dictionary files produced by these converters. Use only your own trusted outputs. The 5 fps checkpoint requires the 5 fps features, and the original-rate checkpoint requires original-rate features. The full processed dataset is required for this command because EEG normalization is computed from the fold's original fitting subjects. The loader reads all three modalities into memory, even for one held-out subject. Use a lab machine with sufficient RAM for this step. [Reproduction guide](REPRODUCE.md) · [EAV v3 authorization](https://zenodo.org/records/13799131)

```bash
python -B scripts/infer_eav.py --bundle experiments/local_checkpoints \
  --condition 5fps --fold 0 --subject 10 \
  --data-dir data/processed/EAV/controlled_5fps_v1 --adapt \
  --output experiments/held_out_inference.json
```

Fold 0 holds out subjects 10, 20, 24, 34 and 42. The command evaluates the 100 speaking trials for subject 10. It returns the predicted classes and logits before adaptation and then after refitting batch-normalization with that subject's unlabeled inputs. Labels are used only to calculate the two scores. Omit `--adapt` for pre-adaptation inference alone. Use `--device cuda:0` if PyTorch sees a compatible NVIDIA GPU. Use a fresh output filename for each run.

The Spark CPU replay matched all 100 saved classes before and after adaptation for fold 0 subject 10. Its raw scores differed slightly from the recorded GPU scores. The replay is a one-subject check; the full reported EAV evaluation covers 42 subjects across ten folds. [Full report](../analyses/eav_paper_protocol/FINAL_EAV_REPORT.pdf)

## Troubleshooting

- **Checkpoint checksum mismatch.** Recopy the ZIP and verify the sidecar before extracting it.
- **Unexpected model keys.** Check that the pinned upstream commit is checked out and the checkpoint came from the prepared bundle.
- **CUDA unavailable.** Use the CPU command or install a compatible CUDA-enabled PyTorch build.
- **Subject rejected.** Use one of the held-out subject IDs printed by the script for the chosen fold.
