# Smallest native-device experiment, approval required

Run from the parent workspace. This one frozen forward reproduces the historical native-rate model with its matching historical inputs, with original validation batch, class ordering, checkpoint and strict tolerance. It neither fits a model nor opens an outer subject's sensor files. Change original to 5fps to investigate the earlier loss discrepancy on its own evidence. No existing GPU command can replay an author-preprocessed checkpoint until that model has been trained.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  EEG-MoCE/.venv-eegmoce-training/bin/python -B \
  EEG_MoCE_Order_Consensus/research_audit/round_02/replay.py EEG-MoCE \
  --vision original --device cuda:0 --archived-batch
```

The first learning experiment uses the author-input B0 anchor and the matched-mass/consensus pair. Use the [three sequential commands and prerequisites](../round_03/EXACT_RUN_COMMANDS.md).
