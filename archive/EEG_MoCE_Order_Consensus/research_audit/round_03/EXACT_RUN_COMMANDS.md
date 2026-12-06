# Local execution order

Start in the parent workspace containing the author ZIP. The commands assume Bash. The two Python environments serve different purposes.

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
R="$PWD/EEG_MoCE_Order_Consensus/research_audit"
A="$PWD/EEG-MoCE"
PY="$A/.venv-eegmoce-training/bin/python"
OUT="$PWD/EEG_MoCE_Order_Consensus/author_inputs_v1"
RAW="$A/data/raw/EAV/EAV"
export EEG_MOCE_UPSTREAM="$A/EEG-MoCE"
test "$(git -C "$EEG_MOCE_UPSTREAM" rev-parse HEAD)" = abf2a7ebc82ca0b86cced7914706865262e0ac42
git -C "$EEG_MOCE_UPSTREAM" diff --quiet HEAD
"$A/.venv-eav-pilot/bin/python" -B "$R/round_03/check_inputs.py"
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s "$PWD/EEG_MoCE_Order_Consensus/eeg-moce-interaction/tests" -v
CUDA_VISIBLE_DEVICES='' "$PY" -B "$R/checks/test_cpu_audit.py"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$R/checks/verify_archive.py" "$A" --verify-features
```

The 4,200-link speaking-only Video directory already exists. To reconstruct it at a new path, pass `--vision-out /path/to/new/Video` to check_inputs.py. It verifies the full extraction hashes before creating links. The source files must stay in place.

## First approval boundary

Create the exact CPU preprocessing environment and compare one subject. This requires approval for installation. The evaluator uses only NumPy, SciPy and the author's audio dependencies.

```bash
conda create -y -p "$OUT/prep-env" python=3.10.18 pip
PREP="$OUT/prep-env/bin/python"
"$PREP" -m pip install -r EAV_preprocessing/requirements.txt
"$PREP" -m pip check
"$PREP" -B "$R/round_03/check_inputs.py" --check-audio
```

Expect the two historical arrays to differ. Inspect the new results for shapes, class order and numeric ranges. The email reports author-side byte equality. Comparing against the historical local conversion cannot certify byte equality with private conference arrays.

## Build only after approval for all subjects

Use a new staging directory for EEG and Audio. Use the staging directory as the versioned input root after the complete trial audit passes. Preserve the staging directory on interruption.

```bash
test ! -e "$OUT/EEG" && test ! -e "$OUT/Audio"
STAGE="$(mktemp -d "$OUT/staging.XXXXXXXX")"
ln -s "$OUT/Video" "$STAGE/Video"
"$PREP" -B EAV_preprocessing/Dataload_eeg.py --raw "$RAW" --out "$STAGE/EEG"
"$PREP" -B EAV_preprocessing/audio_melspec.py --raw "$RAW" --out "$STAGE/Audio"
"$PREP" -B "$R/round_03/verify_author_build.py" "$STAGE"
# Use one verified directory for all subsequent runs.
INPUTS="$STAGE"
```

The author README also gives a full extractor for all 8,400 clips. The 4,200 listening clips have no role in this classifier. A fresh validation of the extraction itself would require extracting an approved speaking clip with the same model files and comparing every AU before any larger rerun.

## Frozen checkpoint and first learning comparison

The first block is the smallest GPU diagnostic. It has a strict numerical assertion and reads historical original-rate inputs to match its checkpoint. Substituting the new author inputs would confound this test. Repeat with `--vision 5fps` specifically to localize the original 0.0000111 discrepancy. Run each independently because a failed assertion exits nonzero. No author-input checkpoint exists yet.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -B "$R/round_02/replay.py" "$A" --vision original --device cuda:0 --archived-batch
```

After data verification and GPU approval, train the original B0 anchor on the corrected input first, then run the matched pair. Each result directory must be new. The runner uses only fold-0 fitting participants, with seven reserved for development and 30 for training. A single initialization is a screen. The implementation has passed import and CLI checks. Its first end-to-end CUDA run is pending.

```bash
RUN="$(mktemp -d "$OUT/inner-pilot.XXXXXXXX")"
for mode in upstream matched_mass order_consensus; do
  CUDA_VISIBLE_DEVICES=0 "$PY" -B "$R/round_03/inner_pilot.py" "$INPUTS" "$RUN/$mode" --mode "$mode"
done
```

For uncertainty analysis pair subjects across arms. For a later frozen evaluation use the ten stored outer splits, with each subject tested once per seed. The existing full-run drivers target historical data and expose outer outcomes, so they are unsuitable for development.
