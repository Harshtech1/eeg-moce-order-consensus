# Reproduction commands and next experiment

Run the blocks from the workspace containing `eeg-moce-interaction/` and `research_audit/`. The adjacent `../EEG-MoCE/` reproduction has the data and the matching Python. The commands in the first two sections read the archive. No package installation or download is needed.

## Current CPU checks

```bash
set -eu
WORK="$(pwd -P)"
PROJECT="$WORK/eeg-moce-interaction"
AUDIT="$WORK/research_audit"
ARCHIVE="$(realpath "$WORK/../EEG-MoCE")"
PY="$ARCHIVE/.venv-eegmoce-training/bin/python"
export EEG_MOCE_UPSTREAM="$ARCHIVE/EEG-MoCE"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
test "$(git -C "$EEG_MOCE_UPSTREAM" rev-parse HEAD)" = abf2a7ebc82ca0b86cced7914706865262e0ac42
git -C "$EEG_MOCE_UPSTREAM" diff --quiet HEAD --
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s "$PROJECT/tests" -v
CUDA_VISIBLE_DEVICES='' "$PY" -B "$AUDIT/checks/test_cpu_audit.py"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$AUDIT/checks/verify_archive.py" "$ARCHIVE" --verify-features
CUDA_VISIBLE_DEVICES='' "$PY" -B "$AUDIT/checks/profile_cpu.py"
md5sum "$ARCHIVE/data/raw/EAV/EAV.zip"
```

`verify_archive.py` checks both original run receipts and compares their subject mean and SD to the exported JSON. The optional feature pass compares dictionaries to 4,200 hashed numeric files plus both AU exports. The raw zip MD5 should be `f8224bb9724d6007b3b4830629b6e3f7`. The CPU profiler reports current machine timings, which vary across executions. [Measured outcomes](TEST_REPORT.md)

The following command reproduces the separate fitting-side geometry measurement and the observed failing loss check. Use it as a diagnostic in its own shell or after the other checks have completed. Exit 1 on this host indicates the retained $10^{-8}$ loss assertion. The full-batch option follows the archive's validation ordering and normalization routine and takes more host memory.

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B "$AUDIT/checks/validation_geometry.py" \
    "$ARCHIVE" --device cpu --archived-batch
```

## Frozen-checkpoint validation replay after GPU approval

Run the identical input preparation, checkpoint and read-only probe on the GB10. This changes the device/backend while preserving the archived 740-trial batch. No optimizer, training or outer-label evaluation is involved. Compare the printed CE, BA, F1 and geometry quantiles with the CPU report. If the native-device loss also disagrees, record that exit and compare the original loader outputs and per-stage activations before using these numbers as a golden replay. The existing checkpoint contains adequate information to test state equality. The archive has no per-trial validation logits for direct localization.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -B "$AUDIT/checks/validation_geometry.py" \
    "$ARCHIVE" --device cuda:0 --archived-batch
```

On a clean native-device match, a fitting-side intervention can ask whether corrupting each sensor exposes a stronger independent curvature direction. Keep the same identity key map, trial IDs, normalizer and checkpoint. Each command prints the three quantiles defined in the test report. These investigate the geometry of a frozen B0 embedding, not the accuracy of a trained P model. The GPU versions were prepared but have not been executed.

```bash
for sensor in eeg audio vision; do
    CUDA_VISIBLE_DEVICES=0 "$PY" -B "$AUDIT/checks/validation_geometry.py" \
        "$ARCHIVE" --device cuda:0 --archived-batch --stress "$sensor"
done
```

## First learning comparison

The scientific priority is **B5 versus B6, B7 and one-step**, using only fitting-side validation for decisions. A validation-only trainer with grouped inner splits is an approval-gated implementation item. The existing runners always evaluate outer subjects after fitting. The source tree currently exposes no command that can truthfully be described as a P-family or five-initialization training command. The machine-readable manifest specifies each intended arm and seed. [Experiment matrix](experiment_matrix.json) · [Implementation plan](IMPLEMENTATION_PLAN.md)

### Existing frozen comparisons after approval and design lock

The commands below are executable recipes for the **historical-match** seed-42 arms. Running them consumes outer-fold scores. Use them only after a design freeze for those subjects, or in a sealed scoring process with no result used for subsequent selection. Fold 0 alone is an engineering pilot with five test participants. The ten-fold and five-seed studies are outside the present audit.

Create an isolated run root in a **fresh directory**. Copy only the driver sources into it and link the pinned code, data and conversion receipts. Keep the original experiment and audit output directories out of the staging tree.

```bash
RUN="$(mktemp -d "$WORK/eav-approved-pilot.XXXXXXXX")"
mkdir -p "$RUN/scripts" "$RUN/analyses/eav_vision_5fps" "$RUN/reports/audit"
for source in run_geometry_eav.py run_interaction_eav.py geometry_attention.py \
              order_consensus_attention.py run_eav_short_debug.py \
              compare_geometry_runs.py evaluate_geometry_stress.py; do
    cp "$PROJECT/scripts/$source" "$RUN/scripts/$source"
done
cp "$PROJECT/analyses/eav_vision_5fps/run_debug.py" "$RUN/analyses/eav_vision_5fps/"
ln -s "$EEG_MOCE_UPSTREAM" "$RUN/EEG-MoCE"
ln -s "$ARCHIVE/data" "$RUN/data"
for inputs in released_code_full_v1 controlled_5fps_v1; do
    ln -s "$ARCHIVE/reports/audit/$inputs" "$RUN/reports/audit/$inputs"
done
cd "$RUN"
```

Four existing interaction arms, same seed and fold, sequential on one GPU. B0 uses the identical outer fold in the native historical archive. To generate a B0 with the new runner and identical run layout, run the second command block's `upstream` arm.

```bash
for mode in order_consensus matched_mass query_skip one_step; do
    CUDA_VISIBLE_DEVICES=0 "$PY" -B scripts/run_interaction_eav.py \
        --vision 5fps --mode "$mode" --fold 0 --device cuda:0
done
"$PY" -B scripts/compare_geometry_runs.py \
    --baseline experiments/eav_interaction/5fps/matched_mass/seed42 \
    --variant experiments/eav_interaction/5fps/order_consensus/seed42 \
    --allow-partial --output comparisons/fold0_consensus_vs_mass
```

Existing B0–B4 and the flat geometry control can be selected independently. These listed arms are configurations rather than a request to run them all. Retain the same run root for a receipt-verified resume. Start another new root for a new run.

```bash
for mode in upstream euclidean hyperbolic static adaptive flat_control; do
    CUDA_VISIBLE_DEVICES=0 "$PY" -B scripts/run_geometry_eav.py \
        --vision 5fps --mode "$mode" --fold 0 --device cuda:0
done
```

A completed, newly staged run can be replayed under the existing temporal corruption. The stress evaluator expects this flat receipted output layout. Its restore function cannot directly consume the historical nested-attempt B0 layout. Its clean-logit replay must pass before it publishes perturbed predictions.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -B scripts/evaluate_geometry_stress.py \
    --run experiments/eav_interaction/5fps/order_consensus/seed42 \
    --fold 0 --modality vision --device cuda:0 \
    --output comparisons/fold0_consensus_vision_stress
```

Training outputs live beneath `$RUN/experiments`. Comparisons require new output paths and a matched set of completed folds. Do not compare a ten-fold run directly to a fold-0 directory using `--allow-partial`. Both sides must contain the same keys. Record the stage path, code hashes and exact command with each future result.
