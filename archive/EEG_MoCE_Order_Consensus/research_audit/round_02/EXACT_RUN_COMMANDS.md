# CPU diagnostic entry points

From the parent directory containing EEG-MoCE, run the following. The two replay commands are independent strict checks. Each currently exits 1 at the CE comparison after printing metrics, ranks and geometry diagnostics.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
R="$PWD/EEG_MoCE_Order_Consensus/research_audit/round_02"
PY="$PWD/EEG-MoCE/.venv-eegmoce-training/bin/python"
"$PY" -B "$R/synthetic.py"
"$PY" -B "$R/curvature_sweep.py"
"$PY" -B "$R/replay.py" EEG-MoCE --vision original --archived-batch
"$PY" -B "$R/replay.py" EEG-MoCE --vision 5fps --archived-batch
```

The [sequential runbook](../round_03/EXACT_RUN_COMMANDS.md) includes restoration by explicit paths, CPU tests, verified video reuse, dependency pins, author preprocessing, data validation and the grouped pilot commands.
