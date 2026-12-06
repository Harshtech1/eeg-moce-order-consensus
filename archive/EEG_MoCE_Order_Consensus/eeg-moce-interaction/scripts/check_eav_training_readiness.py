#!/usr/bin/env python3
"""Fail closed until conversion, independent QA, runtime, and CUDA are ready."""
import argparse
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-sandbox-cuda-unavailable', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = root / 'reports/audit/released_code_full_v1'
    config = json.loads((root / 'configs/eav_released_code_baseline_v1.json').read_text())
    checks = {}

    required = ['completion.json', 'REPORT.md', 'outer_folds.json', 'independent_qa_full.json']
    checks['conversion_artifacts'] = {name: (report / name).is_file() for name in required}
    checks['conversion_complete'] = all(checks['conversion_artifacts'].values())
    if checks['conversion_complete']:
        done = json.loads((report / 'completion.json').read_text())
        checks['trial_count'] = done.get('count') == 4200
        checks['class_counts'] = done.get('class_counts') == {str(i): 840 for i in range(5)}
        checks['subject_counts'] = len(done.get('per_subject', {})) == 42 and set(done['per_subject'].values()) == {100}
        checks['quality_review_count'] = len(done.get('quality_review', []))
        review_path = report / 'quality_review_decision.json'
        checks['quality_review_recorded'] = review_path.is_file()
        if review_path.is_file():
            review = json.loads(review_path.read_text())
            expected_flags = {(item['subject'], int(item['trial'])) for item in done.get('quality_review', [])}
            reviewed_flags = {(item['subject'], int(item['trial_id'])) for item in review.get('reviewed_trials', [])}
            checks['quality_review_approved'] = (
                review.get('approved_for_smoke_test') is True
                and expected_flags == reviewed_flags
                and all(item.get('decision') == 'retain' for item in review.get('reviewed_trials', []))
            )
        else:
            checks['quality_review_approved'] = checks['quality_review_count'] == 0
    else:
        checks.update(trial_count=False, class_counts=False, subject_counts=False,
                      quality_review_count='pending', quality_review_recorded=False,
                      quality_review_approved=False)

    versions = {'python': platform.python_version(), 'machine': platform.machine()}
    missing = []
    for name in ['torch', 'numpy', 'pandas', 'scipy', 'sklearn', 'geoopt']:
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, '__version__', 'present')
        except Exception as exc:
            missing.append({'module': name, 'error': f'{type(exc).__name__}: {exc}'})
    checks['runtime_imports'] = not missing
    checks['missing_imports'] = missing
    try:
        import torch
        checks['cuda_available'] = torch.cuda.is_available()
        checks['cuda_devices'] = torch.cuda.device_count()
        if checks['cuda_available']:
            tensor = torch.ones(1, device='cuda')
            checks['cuda_allocation'] = tensor.item() == 1
            checks['cuda_name'] = torch.cuda.get_device_name(0)
        else:
            checks['cuda_allocation'] = False
    except Exception as exc:
        checks['cuda_available'] = checks['cuda_allocation'] = False
        checks['cuda_error'] = repr(exc)

    upstream = root / 'EEG-MoCE'
    checks['upstream_commit'] = subprocess.run(
        ['git', '-C', str(upstream), 'rev-parse', 'HEAD'],
        capture_output=True, text=True, check=True).stdout.strip()
    # Ignore untracked interpreter caches; require every tracked source file to match HEAD.
    checks['upstream_clean'] = subprocess.run(
        ['git', '-C', str(upstream), 'diff', '--quiet', 'HEAD', '--'], check=False).returncode == 0
    checks['baseline_config'] = config
    blockers = []
    for key in ['conversion_complete', 'trial_count', 'class_counts', 'subject_counts',
                'runtime_imports', 'upstream_clean']:
        if not checks[key]:
            blockers.append(key)
    if not checks['cuda_available'] and not args.allow_sandbox_cuda_unavailable:
        blockers.append('cuda_available')
    if checks['conversion_complete'] and checks['quality_review_count'] and not checks['quality_review_approved']:
        blockers.append('quality_review_required')
    result = {'ready': not blockers, 'blockers': blockers, 'checks': checks, 'versions': versions,
              'note': 'This script performs no model training.'}
    out = report / 'training_readiness.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
