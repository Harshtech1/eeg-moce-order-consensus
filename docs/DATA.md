# Preparing local inputs

## Order Consensus and its same-input baseline

Start from your authorized extracted EAV v3 release. The raw directory must contain `subject1` through `subject42`, each with `EEG/`, `Audio/` and `Video/`. Install FFmpeg with libx264 and the [OpenFace FeatureExtraction executable](https://github.com/TadasBaltrusaitis/OpenFace) with AU models on the workstation. The historical build used OpenFace commit `3d4b5cf8d96138be42bed229447f36cbb09a5a29` and FFmpeg 6.1.1. Make FFmpeg discoverable on PATH and configure the OpenFace shared libraries for your installation.

On the original ARM64 workstation we used [this small CMake patch](../preprocessing/openface-aarch64.patch) to enable SSE compiler flags only on x86. If building the pinned OpenFace version with GCC on ARM64, apply it in the OpenFace checkout before configuring CMake.

Run these commands from the release root. Use a separate preprocessing environment because the recorded SciPy version differs from the version used by the training model.

```bash
python3.11 -m venv .venv-prep
.venv-prep/bin/python -m pip install -r preprocessing/requirements.txt
RAW=/path/to/authorized/EAV
FIVE=/path/to/private/controlled_5fps
FACE=/path/to/OpenFace/build/bin/FeatureExtraction
.venv-prep/bin/python -m preprocessing.prepare_5fps --raw "$RAW" --out "$FIVE" --openface "$FACE" --subject 1
.venv-prep/bin/python -m preprocessing.prepare_5fps --raw "$RAW" --out "$FIVE" --openface "$FACE"
.venv/bin/python train.py --model order_consensus --data "$FIVE" --check-only
```

The first command that runs the builder processes one participant. The next verifies completed participants and processes the rest. A fresh build needs an empty output directory. The raw source is read-only throughout the build. The command retains failed facial detections in the CSVs as in the archived protocol and records their count in each local subject receipt. OpenFace is the slow preprocessing step.

| Input | Historical 5 fps preparation |
|---|---|
| EEG | Five speaking classes. Fourth-order 0.5–45 Hz Butterworth filter followed by 500-to-100 Hz resampling. Each trial has 30 channels by 2,000 samples. |
| Audio | Use the first 20 seconds at 16 kHz, 128 log-mel bands, 400-sample window, 320-sample hop and FFT length 512. Right-pad to 1,024 frames. |
| Video | Resample before OpenFace with FFmpeg at 5 fps. Extract AUs and retain timestamps in [0,20) seconds. The pinned loader left-pads 100 measurement rows with 503 zero rows. |

The loader-facing layout also accepts an existing locally authorized prepared build. When relocating a build, resolve or preserve all link targets; the included builder uses relative links within its output tree.

```text
controlled_5fps/
  eeg/subject_01_eeg.dat
  audio/subject_01_au.dat
  vision/subject1/Video_AU/*_Speaking_*_AU.csv
  ... through subject 42
```

## Corrected native-frame B0 and author-input pilots

Use the author's EAV preprocessing utilities obtained with permission. Following their README, run `Dataload_eeg.py`, `audio_melspec.py` and `video_au.py` with an authorized raw EAV copy. These scripts produce `EEG/`, `Audio/` and `Video/` in the author-format root. The supplied scripts use their own requirements and Python 3.10.18. Use the training environment again for the following commands.

```bash
NATIVE=/path/to/private/author_native
.venv/bin/python train.py --model corrected_b0 --data "$NATIVE" --check-only
.venv/bin/python train.py --model corrected_b0 --data "$NATIVE" --fold 0
```

The native model uses the last 603 native facial frames via the upstream loader. Author label order is Neutral, Sadness, Anger, Happiness, Calmness. Historical label order is Neutral, Anger, Calmness, Sadness, Happiness. Preflight compares saved labels to emotion names in the paired video filenames.

## Evaluation conventions

Each model uses ten subject-disjoint outer folds, seed 42 per fold, float64, batches of 50, Adam at 0.001 and validation-loss checkpoint selection up to 100 epochs. The historical 5 fps models compute EEG statistics on inner training and validation trials together. Corrected B0 uses inner training trials alone. The local inner trial split is class-stratified; the author subsequently specified stratification by subject-domain and label. Post-adaptation evaluation refits normalization using each held-out participant's unlabeled features. The scoring command weights participants equally.
