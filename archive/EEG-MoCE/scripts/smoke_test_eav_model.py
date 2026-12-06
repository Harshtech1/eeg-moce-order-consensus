#!/usr/bin/env python3
"""One trusted local batch through forward, backward, and optimizer step.

Run only after check_eav_training_readiness.py reports ready. This script reads
locally generated pickle-backed .dat files from the approved processed namespace.
It does not run a training epoch or write a checkpoint.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch


AU_COLUMNS = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r',
    'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r',
    'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU45_r', 'AU01_c',
    'AU02_c', 'AU04_c', 'AU05_c', 'AU06_c', 'AU07_c', 'AU09_c',
    'AU10_c', 'AU12_c', 'AU14_c', 'AU15_c', 'AU17_c', 'AU20_c',
    'AU23_c', 'AU25_c', 'AU26_c', 'AU28_c', 'AU45_c'
]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(args, emit):
    total_started = time.perf_counter()
    emit('scope: exactly one batch; one forward, one backward, one optimizer step')
    parser = argparse.ArgumentParser()
    if not torch.cuda.is_available() or not args.device.startswith('cuda'):
        raise RuntimeError('CUDA is required for this baseline smoke test')
    if args.batch_size < 2:
        raise ValueError('batch-size must be at least 2 for training batch normalization')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'EEG-MoCE'))
    from nets.HMultimodalNet import HMultimodalNet
    from nets import batchnorm as bn

    if args.batch_size % len(args.subjects):
        raise ValueError('batch-size must be divisible by the number of subjects')
    per_subject = args.batch_size // len(args.subjects)
    eeg_parts, audio_parts, vision, labels, ids, domain_values = [], [], [], [], [], []
    input_checksums = {}
    for subject in args.subjects:
        eeg_path = args.data / 'eeg' / f'subject_{subject:02d}_eeg.dat'
        audio_path = args.data / 'audio' / f'subject_{subject:02d}_au.dat'
        # These files are trusted because the full converter generated and hashed them locally.
        eeg_obj = np.load(eeg_path, allow_pickle=True).item()
        audio_obj = np.load(audio_path, allow_pickle=True).item()
        assert np.array_equal(eeg_obj['trial_id'], audio_obj['trial_id'])
        assert np.array_equal(eeg_obj['label'], audio_obj['label'])
        subject_ids = np.asarray(eeg_obj['trial_id'])[:per_subject]
        subject_labels = np.asarray(eeg_obj['label'])[:per_subject]
        eeg_parts.append(eeg_obj['data'][:per_subject])
        audio_parts.append(audio_obj['data'][:per_subject])
        ids.extend(subject_ids.tolist())
        labels.extend(subject_labels.tolist())
        domain_values.extend([subject] * per_subject)
        input_checksums[f'subject_{subject:02d}_eeg_dat'] = sha(eeg_path)
        input_checksums[f'subject_{subject:02d}_audio_dat'] = sha(audio_path)
        folder = args.data / 'vision' / f'subject{subject}' / 'Video_AU'
        for trial_id in subject_ids:
            matches = list(folder.glob(f'{int(trial_id):03d}_Trial_*_Speaking_*_AU.csv'))
            assert len(matches) == 1, f'subject {subject} trial {trial_id}: expected one vision CSV'
            frame = pd.read_csv(matches[0]); frame.columns = frame.columns.str.strip()
            values = frame[AU_COLUMNS].to_numpy(dtype=np.float64)
            if len(values) > 603:
                values = values[-603:]
            elif len(values) < 603:
                values = np.pad(values, ((603 - len(values), 0), (0, 0)))
            vision.append(values)
    ids = np.asarray(ids)
    labels = np.asarray(labels)
    device = torch.device(args.device)
    dtype = torch.float64
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    eeg = torch.as_tensor(np.concatenate(eeg_parts), dtype=dtype, device=device)
    audio = torch.as_tensor(np.concatenate(audio_parts), dtype=dtype, device=device)
    vision = torch.as_tensor(np.stack(vision), dtype=dtype, device=device)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)
    domains = torch.as_tensor(domain_values, dtype=torch.long, device=device)
    model = HMultimodalNet(
        eeg_chunk_size=2000, eeg_num_electrodes=30,
        audio_freq_bins=128, audio_time_frames=1024,
        vision_num_au=35, vision_time_length=603,
        num_classes=5, dropout=0.25,
        bnorm_dispersion=bn.BatchNormDispersion.SCALAR,
        domains=torch.tensor(args.subjects), domain_adaptation=True,
        learnable_curvature=True, curvature_lr_scale=1.0,
        curvature_init=0.5, curvature_mode='mean', curvature_prior_init=0.3,
        device=device, dtype=dtype).to(device=device, dtype=dtype)
    model.train()
    optimizers = model.configure_optimizers(lr=0.001, weight_decay=0.001)
    if not isinstance(optimizers, list):
        optimizers = [optimizers]
    for optimizer in optimizers:
        optimizer.zero_grad()
    parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    optimizer_assignments = []
    assigned = []
    for index, optimizer in enumerate(optimizers):
        groups = []
        for group_index, group in enumerate(optimizer.param_groups):
            names = [parameter_names.get(id(parameter), '<unnamed>') for parameter in group['params']]
            assigned.extend(names)
            groups.append({
                'group': group_index,
                'parameter_tensors': len(names),
                'parameter_names': names,
                'learning_rate': group.get('lr'),
                'weight_decay': group.get('weight_decay'),
                'stabilize': group.get('stabilize')
            })
        optimizer_assignments.append({
            'index': index, 'type': type(optimizer).__name__, 'groups': groups
        })
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if sorted(assigned) != sorted(trainable_names):
        missing = sorted(set(trainable_names) - set(assigned))
        duplicates = sorted(name for name in set(assigned) if assigned.count(name) > 1)
        raise ValueError(f'optimizer assignment mismatch; missing={missing}, duplicates={duplicates}')
    before = [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]
    before_curvatures = model.get_curvatures()
    torch.cuda.synchronize(device)
    batch_started = time.perf_counter()
    logits, features = model(eeg, audio, vision, domains, verify_manifold=True)
    loss = torch.nn.functional.cross_entropy(logits, target)
    if not torch.isfinite(loss):
        raise ValueError('non-finite loss')
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise ValueError('missing or non-finite gradients')
    for optimizer in optimizers:
        optimizer.step()
    torch.cuda.synchronize(device)
    batch_runtime = time.perf_counter() - batch_started
    after = [parameter.detach() for parameter in model.parameters() if parameter.requires_grad]
    changed = sum(not torch.equal(a, b) for a, b in zip(before, after))
    if changed == 0:
        raise ValueError('optimizer step changed no trainable parameter')
    after_curvatures = model.get_curvatures()
    curvature_finite_positive = all(
        np.isfinite(value) and value > 0
        for values in [before_curvatures, after_curvatures]
        for value in values.values()
    )
    if not curvature_finite_positive:
        raise ValueError('curvature became non-finite or non-positive')
    result = {
        'status': 'passed', 'device': str(device), 'gpu': torch.cuda.get_device_name(device),
        'dtype': str(dtype), 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
        'python': platform.python_version(), 'machine': platform.machine(),
        'batch_size': args.batch_size,
        'subjects': args.subjects,
        'samples_per_subject': per_subject,
        'trial_ids': ids.tolist(), 'labels': labels.tolist(),
        'shapes': {'eeg': list(eeg.shape), 'audio': list(audio.shape),
                   'vision': list(vision.shape), 'logits': list(logits.shape)},
        'loss': float(loss.detach().cpu()),
        'gradient_status': {
            'finite': True,
            'trainable_parameter_tensors': len(trainable_names),
            'gradient_tensors_present': len(grads),
            'gradient_tensors_missing': len(trainable_names) - len(grads)
        },
        'changed_parameter_tensors': changed,
        'optimizer_assignments': optimizer_assignments,
        'manifold_validity': {
            'forward_verify_manifold_passed': True,
            'curvature_finite_positive': curvature_finite_positive,
            'curvatures_before': before_curvatures,
            'curvatures_after': after_curvatures
        },
        'runtime_seconds': {
            'forward_backward_optimizer': batch_runtime,
            'total_including_input_and_model_setup': time.perf_counter() - total_started
        },
        'gpu_memory_bytes': {
            'peak_allocated': torch.cuda.max_memory_allocated(device),
            'peak_reserved': torch.cuda.max_memory_reserved(device),
            'allocated_after_step': torch.cuda.memory_allocated(device),
            'reserved_after_step': torch.cuda.memory_reserved(device)
        },
        'input_checksums': input_checksums,
        'scope': 'one batch only; no epoch, checkpoint, or reported model result'
    }
    emit(f"input shapes: eeg={tuple(eeg.shape)} audio={tuple(audio.shape)} vision={tuple(vision.shape)}")
    emit(f'trial_ids={ids.tolist()} labels={labels.tolist()} dtype={dtype} device={device}')
    emit(f'loss={result["loss"]:.12f}; gradients finite; changed tensors={changed}')
    emit(f'manifold verification passed; peak allocated={result["gpu_memory_bytes"]["peak_allocated"]} bytes')
    emit(f'batch runtime={batch_runtime:.6f} seconds')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path,
                        default=Path('data/processed/EAV/released_code_full_v1'))
    parser.add_argument('--subjects', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    lines = []

    def emit(message):
        line = str(message)
        lines.append(line)
        print(line, flush=True)

    try:
        result = run(args, emit)
        emit('verdict: PASS')
        exit_code = 0
    except Exception as exc:
        emit(f'error: {type(exc).__name__}: {exc}')
        lines.append(traceback.format_exc())
        result = {
            'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc),
            'traceback': traceback.format_exc(),
            'scope': 'one batch only; no epoch, checkpoint, or reported model result'
        }
        emit('verdict: FAIL')
        exit_code = 1
    (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output_dir / 'smoke.log').write_text('\n'.join(lines) + '\n')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
