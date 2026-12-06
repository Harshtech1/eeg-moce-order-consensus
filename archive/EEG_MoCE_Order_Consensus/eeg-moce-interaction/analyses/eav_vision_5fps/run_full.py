"""Run the authorized ten folds sequentially, recording immutable successful attempts."""
import argparse
import contextlib
import fcntl
import json
import os
import platform
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from run_debug import run, sha

root = Path(__file__).resolve().parents[2]
out = root / 'experiments/eav_reproduction/controlled_5fps_full_v1'
vision_audit = root / 'reports/audit/controlled_5fps_v1'
audit = root / 'reports/audit/released_code_full_v1'


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def metrics(frame):
    return pd.Series(dict(balanced_accuracy=balanced_accuracy_score(frame.y_true, frame.y_pred),
                          macro_f1=f1_score(frame.y_true, frame.y_pred, average='macro')))


def main():
    os.chdir(root)
    out.mkdir(exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    conversion = json.loads((vision_audit / 'completion.json').read_text())
    assert conversion['count'] == 4200 and conversion['subjects'] == 42
    assert conversion['folds'] == 10 and not conversion['exclusions']
    assert [(r['subject'], r['trial'], r['failed_frames']) for r in conversion['flags']] == [('subject12', 132, 4)]
    assert (vision_audit / 'QUALITY_REVIEW.md').is_file()
    folds = json.loads((audit / 'outer_folds.json').read_text())['folds']
    source = pd.read_json(audit / 'manifest.jsonl', lines=True)
    keys = {(int(r.subject_id[7:]), int(r.trial_id)): int(r.label) for r in source.itertuples()}
    assert len(keys) == 4200 and len(folds) == 10
    seen = set()
    for i, fold in enumerate(folds):
        train, test = (set(map(tuple, fold[k])) for k in ('train','test'))
        assert fold['fold']==i and train | test == set(keys) and not seen & test
        assert not {s for s,t in train} & {s for s,t in test}
        seen.update(test)
    assert seen == set(keys)
    command = [sys.executable, '-B', '-u', 'analyses/eav_vision_5fps/run_full.py']
    commit = subprocess.check_output(['git','-C','EEG-MoCE','rev-parse','HEAD'],text=True).strip()
    assert commit == 'abf2a7ebc82ca0b86cced7914706865262e0ac42'
    subprocess.run(['git','-C','EEG-MoCE','diff','--quiet','HEAD'],check=True)
    config = json.loads((root / 'configs/eav_released_code_baseline_v1.json').read_text())
    config.update(training_authorized=True, verify_manifold=True,
                  name='controlled_5fps_full_v1', status='controlled protocol alternative',
                  data_namespace='data/processed/EAV/controlled_5fps_v1',
                  entrypoint='analyses/eav_vision_5fps/run_full.py')
    provenance = dict(command=shlex.join(command), commit=commit, settings=config,
        seed_policy='Initialize each fresh fold process-equivalent model at seed 42, matching the debug runner.',
        files={str(p.relative_to(root)):sha(p) for p in [audit/'manifest.jsonl',audit/'outer_folds.json',
            audit/'completion.json',Path(__file__).resolve(),root/'analyses/eav_vision_5fps/run_debug.py',
            vision_audit/'completion.json',vision_audit/'config.json',vision_audit/'QUALITY_REVIEW.md',
            root/'EEG-MoCE/main-Multimodal.py']},
        environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),
        python=sys.version, machine=platform.machine(), gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    meta=out/'provenance.json'
    if meta.exists(): assert json.loads(meta.read_text())==provenance,'Run provenance changed'
    else: write(meta,provenance)
    frames=[]; summaries=[]
    for i,fold in enumerate(folds):
        folder=out/f'fold_{i:02}';folder.mkdir(exist_ok=True)
        receipt=folder/'complete.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text()); attempt=folder/saved['attempt']
            assert all(sha(attempt/k)==v for k,v in saved['sha256'].items())
            print(f'Fold {i} verified and skipped',flush=True)
        else:
            attempt=folder/f'attempt_{time.time_ns()}'; attempt.mkdir()
            print(f'Starting fold {i} in {attempt.name}',flush=True)
            args=argparse.Namespace(fold=i, epochs=100,batch_size=50,device='cuda:0',output_dir=attempt,baseline=True)
            with (attempt/'run.log').open('x', buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    result = run(args,root)
                    result.update(label='5 fps controlled protocol alternative', full_baseline_started=False)
                    write(attempt/'summary.json', result)
                except BaseException:
                    traceback.print_exc();raise
        summary=json.loads((attempt/'summary.json').read_text())
        predictions=pd.read_csv(attempt/'predictions.csv')
        test=set(map(tuple,fold['test']))
        assert len(predictions)==len(test) and set(zip(predictions.subject,predictions.trial_id))==test
        assert all(keys[(r.subject,r.trial_id)]==r.y_true for r in predictions.itertuples())
        assert summary['checkpoint']['restored_exactly'] and summary['adam_only']
        assert np.isfinite(predictions.filter(regex='logit_').to_numpy()).all()
        assert np.array_equal(predictions.filter(regex='^pre_logit_').to_numpy().argmax(1),
                              predictions.y_pred_pre_adaptation)
        assert np.array_equal(predictions.filter(regex='^logit_').to_numpy().argmax(1), predictions.y_pred)
        for subject, group in predictions.groupby('subject'):
            ref=next(m for m in summary['subject_metrics'] if m['subject']==subject)
            assert np.allclose(metrics(group),[ref['balanced_accuracy'],ref['macro_f1']],atol=1e-12,rtol=0)
        if not receipt.exists():
            write(receipt,dict(attempt=attempt.name,sha256={p.name:sha(p) for p in attempt.iterdir() if p.is_file()}))
        frames.append(predictions); summaries.append(summary)
    data=pd.concat(frames,ignore_index=True)
    assert len(data)==4200 and not data.duplicated(['subject','trial_id']).any()
    subjects=data.groupby(['fold','subject']).apply(metrics,include_groups=False)
    perf=data.groupby('fold').apply(metrics,include_groups=False)
    subjects.to_csv(out/'subject_metrics.csv');perf.to_csv(out/'fold_metrics.csv')
    original = pd.read_csv(root/'analyses/eav_released_code_v1/final/subjects.csv')
    paired = original.merge(subjects.reset_index(), on=['fold','subject'], validate='one_to_one')
    assert len(paired) == 42
    for metric in ('balanced_accuracy', 'macro_f1'):
        paired[f'post_{metric}_delta_5fps_minus_original'] = paired[metric] - paired[f'post_{metric}']
    paired.to_csv(out/'paired_subject_metrics.csv', index=False)
    seconds=sum(s['total_seconds'] for s in summaries)
    (out/'REPORT.md').write_text(f"""# 5 fps EAV controlled protocol alternative

All ten folds completed with {len(data)} held-out predictions, 42 subjects and zero exclusions. Successful fold runtimes total {seconds/3600:.2f} hours. The run contains {sum(len(list(f.glob('attempt_*'))) for f in out.glob('fold_*'))-10} additional incomplete attempts.

The released entrypoint averages the 42 subject records and computes their sample standard deviation (main-Multimodal.py, lines 523–529). Balanced accuracy was {subjects.balanced_accuracy.mean():.4f} ± {subjects.balanced_accuracy.std():.4f} and macro-F1 was {subjects.macro_f1.mean():.4f} ± {subjects.macro_f1.std():.4f}. Fold metrics use pooled trial predictions within each fold. Predictions were read back from disk for recomputation.

The paper reports EAV balanced accuracy 75.88 ± 8.31% and macro-F1 75.47 ± 8.66%. The precise aggregation unit for its table remains unverified. Comparisons depend on our source-scale EEG, first-20-second audio crop, mel settings and 5 fps OpenFace extraction with 503 leading zero rows. Each fold uses seed 42 and an independently initialized model. Test subjects are outside fitting. Fitting subjects overlap between training and validation. Adam uses 0.001 regular decay and zero curvature decay. Curvature warmup is inactive. Each held-out subject supplies unlabeled features for its own batch-normalization refit using a fresh copy of the restored model.
""")
    print('Completed all ten folds',flush=True)

if __name__=='__main__': main()
