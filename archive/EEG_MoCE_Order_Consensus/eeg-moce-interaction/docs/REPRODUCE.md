# EAV reproduction guide

## Runtime and data layout

Run commands from the root of this repository on a compatible Linux host with CUDA PyTorch and OpenFace. Preprocessing uses Python with NumPy, SciPy, pandas and scikit-learn, FFmpeg for video sampling, and the OpenFace `FeatureExtraction` binary with AU models. For the recorded training environment, see [observed settings](../results/released_code_baseline_v1_settings.json). The Spark measurements used ARM64 Python 3.11, PyTorch 2.11.0+cu130, NumPy 1.26.4 and SciPy 1.11.4. Use matching versions where practical, especially for SciPy and scikit-learn.

```bash
git clone https://github.com/zhourunhe/EEG-MoCE.git EEG-MoCE
git -C EEG-MoCE checkout --detach abf2a7ebc82ca0b86cced7914706865262e0ac42
```

Place the extracted authorized EAV archive at `data/raw/EAV/EAV/`, with `subject1` through `subject42` directly beneath it. Use the [OpenFace installation guide](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Unix-Installation). The scripts expect the binary at `tools/OpenFace/build/bin/FeatureExtraction`, with its models discoverable from its directory and runtime libraries available. The Spark build used OpenFace commit `3d4b5cf8d96138be42bed229447f36cbb09a5a29`. The converter supplies `.envs/openface/lib` as the project library prefix.

Set `python` to your isolated preprocessing or training interpreter as appropriate. The released loader reads locally generated pickle-backed dictionary files. Generate those files from your authorized dataset and load them from the same trusted workspace.

## Prepare and validate data

```bash
python -B scripts/inventory_eav_sources.py data/raw/EAV/EAV reports/audit/eav_source_inventory
python -B scripts/pilot_eav_conversion.py --out data/interim/EAV/exploratory_pilot_v1
LD_LIBRARY_PATH="$PWD/.envs/openface/lib" python -B scripts/run_openface_pilot.py \
  --binary tools/OpenFace/build/bin/FeatureExtraction --out data/interim/EAV/openface_pilot_v1
python -B scripts/validate_openface_pilot.py --vision data/interim/EAV/openface_pilot_v1 \
  --out data/processed/EAV/released_code_pilot_v1
python -B scripts/convert_eav_full.py --gate
python -B scripts/convert_eav_full.py
python -B scripts/verify_eav_conversion.py
python -B analyses/eav_vision_5fps/convert_full.py
```

Review recorded OpenFace detection failures before training. The original experiment retained all trials, including one 5 fps trial with four failed detections. The 5 fps training driver checks for that historical QA finding and a local `reports/audit/controlled_5fps_v1/QUALITY_REVIEW.md`. For a new build, review the actual flags and record the outcome. A different flag set requires reviewing the driver expectation and labelling the resulting run accordingly.

## Train and audit

After the data checks pass, exercise one CUDA batch and a short debug fold before either full run. See `--help` on `scripts/smoke_test_eav_model.py`, `scripts/run_eav_short_debug.py` and `analyses/eav_vision_5fps/run_debug.py` for their inputs and output directory arguments.

```bash
python -B -u scripts/run_full_eav.py
```

Run the full drivers sequentially on a single GPU. Each uses up to 100 epochs per fold, checkpoint selection by validation loss, and seed 42 per fold. They write fold receipts and verify completed folds on resume. The published rerun code uses fixed output namespaces beneath `experiments/eav_reproduction/`, so a fresh workspace is the simplest way to start a separate run. The 5 fps driver reads the original-rate subject table when it builds the paired comparison.

After the original-rate driver completes:

```bash
python -B reports/audit/released_code_baseline_v1_monitor/audit.py
python -B analyses/eav_released_code_v1/analyze.py --mode final \
  --output analyses/eav_released_code_v1/final
```

After the original-rate audit and analysis complete, run the 5 fps training driver:

```bash
python -B -u analyses/eav_vision_5fps/run_full.py
```

After the 5 fps driver completes:

```bash
python -B reports/audit/controlled_5fps_full_v1_monitor/audit.py
python -B analyses/eav_paper_protocol/plot_eav_report.py
```

The audits read saved predictions and restore receipts to independently verify coverage and compute metrics. The final plotting script requires both completed runs. Aggregate reference results are included under `results/`.
