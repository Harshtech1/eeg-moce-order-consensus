"""Independent read-only QA for completed EAV conversion receipts.

Use --subject for a live subject snapshot; omit it after conversion finishes.
Only numeric NPZ files are loaded. Pickle-backed .dat checks are performed by
the separate released loader run after full conversion.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path('data/interim/EAV/released_code_full_v1')
REPORT = Path('reports/audit/released_code_full_v1')
EXPECTED = {'Neutral': 0, 'Anger': 1, 'Calmness': 2, 'Sadness': 3, 'Happiness': 4}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(receipt_path):
    rec = json.loads(receipt_path.read_text())
    sid, tid = rec['subject_id'], rec['trial_id']
    for path, expected in rec['output_checksums'].items():
        assert sha(path) == expected, f'{sid}/{tid}: output hash changed: {path}'
    with np.load(rec['safe_npz'], allow_pickle=False) as z:
        assert z['eeg'].shape == (30, 2000) and z['audio'].shape == (128, 1024)
        assert np.isfinite(z['eeg']).all() and np.isfinite(z['audio']).all()
        assert int(z['trial_id']) == tid
        assert int(z['label']) == rec['label'] == EXPECTED[rec['emotion']]
    raw = pd.read_csv(rec['raw_csv']); raw.columns = raw.columns.str.strip()
    exported = pd.read_csv(rec['loader_csv']); exported.columns = exported.columns.str.strip()
    required = rec['quality']['au_columns'] + ['frame', 'timestamp', 'success', 'confidence']
    assert set(required) <= set(raw.columns) and set(required) <= set(exported.columns)
    chosen = raw.loc[(raw.timestamp >= 0) & (raw.timestamp < 20)].reset_index(drop=True)
    assert len(chosen) == len(exported) == rec['quality']['crop_rows']
    assert len(raw) == rec['quality']['raw_rows']
    assert np.allclose(chosen[required].to_numpy(dtype=float), exported[required].to_numpy(dtype=float),
                       rtol=0, atol=1e-9), f'{sid}/{tid}: exported CSV differs from raw crop'
    assert np.isfinite(exported[required].to_numpy(dtype=float)).all()
    assert rec['quality']['failed_frames'] == int((raw.success != 1).sum())
    assert rec['quality']['loader_pad'] == max(0, 603 - len(exported))
    assert rec['quality']['loader_drop'] == max(0, len(exported) - 603)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', help='Restrict to a completed subject, e.g. subject19')
    args = parser.parse_args()
    paths = sorted(ROOT.glob('subject*/*/receipt.json'))
    if args.subject:
        paths = [p for p in paths if p.parent.parent.name == args.subject]
    assert paths, 'No completed receipts selected'
    records = [check(p) for p in paths]
    ids = [(r['subject_id'], r['trial_id']) for r in records]
    assert len(ids) == len(set(ids)), 'Duplicate subject/trial ID'
    counts = Counter(r['subject_id'] for r in records)
    if args.subject:
        assert counts == {args.subject: 100}, 'Subject is not complete'
    else:
        assert len(records) == 4200 and len(counts) == 42 and set(counts.values()) == {100}
        class_counts = Counter(r['label'] for r in records)
        assert class_counts == {i: 840 for i in range(5)}
        assert (REPORT / 'completion.json').exists(), 'Full loader validation has not completed'
        actual = json.loads((REPORT / 'outer_folds.json').read_text())['folds']
        reference = json.loads((REPORT / 'independent_expected_counts_and_folds.json').read_text())['folds']
        assert len(actual) == len(reference) == 10
        for fold, ref in zip(actual, reference):
            assert sorted({int(s) for s, _ in fold['test']}) == ref['test_subjects']
            assert len(fold['test']) == ref['test_trials']
            assert not ({int(s) for s, _ in fold['test']} & {int(s) for s, _ in fold['train']})
    summary = dict(checked=len(records), subjects=dict(counts), failed_detection_trials=[
        [r['subject_id'], r['trial_id'], r['quality']['failed_frames']]
        for r in records if r['quality']['failed_frames']], errors=[])
    name = f'independent_qa_{args.subject}.json' if args.subject else 'independent_qa_full.json'
    (REPORT / name).write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Passed: {len(records)} trial receipts; {len(summary["failed_detection_trials"])} detection flags retained')


if __name__ == '__main__':
    main()
