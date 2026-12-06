#!/usr/bin/env python3
"""One explicitly labeled EAV debug fold; never a paper or baseline result."""
import argparse
import ast
import contextlib
import copy
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams:
            stream.write(value); stream.flush()
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def finite_curvatures(model):
    values = model.get_curvatures()
    if not all(np.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError(f'non-finite/non-positive curvature: {values}')
    return values


def predict(model, loader, device, dtype):
    model.eval(); logits_out = []; labels_out = []
    with torch.no_grad():
        for features, labels in loader:
            logits, _ = model(
                features['eeg_inputs'].to(device=device, dtype=dtype),
                features['audio_inputs'].to(device=device, dtype=dtype),
                features['vision_inputs'].to(device=device, dtype=dtype),
                features['domains'].to(device=device), verify_manifold=True)
            if not torch.isfinite(logits).all(): raise ValueError('non-finite evaluation logits')
            logits_out.append(logits.cpu()); labels_out.append(labels.cpu())
    return torch.cat(logits_out).numpy(), torch.cat(labels_out).numpy()


def run(args, root):
    started = time.perf_counter()
    upstream = root / 'EEG-MoCE'
    sys.path.insert(0, str(upstream))
    import nets.functionals as fn
    import nets.batchnorm as bn
    from nets.HMultimodalNet import HMultimodalNet
    from nets.trainer import Trainer
    from nets.callbacks import (Callback, EarlyStopping, MomentumBatchNormScheduler,
                                CurvatureWarmupScheduler)
    from nets.utils.data import MultimodalDomainDataset, StratifiedMultimodalDataLoader

    # Execute the released custom trainer class directly from the untouched entrypoint.
    main_source = (upstream / 'main-Multimodal.py').read_text()
    class_node = next(node for node in ast.parse(main_source).body
                      if isinstance(node, ast.ClassDef) and node.name == 'MultimodalTrainer')
    namespace = {'Trainer': Trainer, 'torch': torch, 'np': np, 'fn': fn}
    exec(compile(ast.Module(body=[class_node], type_ignores=[]),
                 str(upstream / 'main-Multimodal.py'), 'exec'), namespace)
    ReleasedTrainer = namespace['MultimodalTrainer']

    class EpochTimer(Callback):
        def __init__(self): self.started = None; self.seconds = []
        def on_train_epoch_start(self, trainer, net): self.started = time.perf_counter()
        def on_train_epoch_end(self, trainer, net): self.seconds.append(time.perf_counter() - self.started)

    class TrackingEarlyStopping(EarlyStopping):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw); self.saved = 0; self.pre_restore_sha = None; self.post_restore_sha = None
        def _save_checkpoint(self, net):
            super()._save_checkpoint(net); self.saved += 1
        def on_fit_end(self, trainer, net):
            self.pre_restore_sha = state_sha(net.state_dict())
            super().on_fit_end(trainer, net)
            self.post_restore_sha = state_sha(net.state_dict())

    class DebugTrainer(ReleasedTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs); self.debug_losses = []; self.missing_gradient_names = set(); self.gradient_finite = True
        def train_epoch(self, model, train_dataloader):
            model.train()
            for batch_idx, (features, target) in enumerate(train_dataloader):
                [callback.on_train_batch_start(self, model, (features, target), batch_idx) for callback in self.callbacks]
                eeg = features['eeg_inputs'].to(dtype=self.dtype_, device=self.device_)
                audio = features['audio_inputs'].to(dtype=self.dtype_, device=self.device_)
                vision = features['vision_inputs'].to(dtype=self.dtype_, device=self.device_)
                domains = features['domains'].to(device=self.device_)
                target = target.to(device=self.device_)
                logits, _ = model(eeg, audio, vision, domains, verify_manifold=True)
                loss = self.loss_fn(logits, target)
                if not torch.isfinite(loss): raise ValueError(f'non-finite train loss at step {self.current_step}')
                loss.backward(); self.debug_losses.append(float(loss.detach().cpu()))
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        if parameter.grad is None: self.missing_gradient_names.add(name)
                        elif not torch.isfinite(parameter.grad).all():
                            self.gradient_finite = False; raise ValueError(f'non-finite gradient: {name}')
                for manifold_name in ['eeg_manifold', 'audio_manifold', 'vision_manifold']:
                    manifold = getattr(model, manifold_name)
                    if manifold.k.grad is not None: torch.nn.utils.clip_grad_norm_([manifold.k], max_norm=1.0)
                for optimizer in self.optimizers: optimizer.step()
                for manifold_name in ['eeg_manifold', 'audio_manifold', 'vision_manifold']:
                    manifold = getattr(model, manifold_name)
                    with torch.no_grad(): manifold.k.clamp_(min=manifold.min_k)
                finite_curvatures(model)
                for optimizer in self.optimizers: optimizer.zero_grad()
                self.current_step += 1

    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device); dtype = torch.float64
    torch.cuda.set_device(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    data = root / 'data/processed/EAV/controlled_5fps_v1'
    eeg_np, audio_np, vision_np, labels_np, subjects, sessions, trial_ids = fn.load_multimodal_dataset(
        str(data / 'eeg'), str(data / 'audio'), str(data / 'vision'), min_vision_trial_length=603)
    labels_np = LabelEncoder().fit_transform(labels_np)
    domains_np = LabelEncoder().fit_transform([f'{s}_{session}' for s, session in zip(subjects, sessions)])
    X_eeg = torch.from_numpy(eeg_np); X_audio = torch.from_numpy(audio_np); X_vision = torch.from_numpy(vision_np)
    y = torch.from_numpy(labels_np); domain = torch.from_numpy(domains_np)

    splits = list(GroupKFold(10).split(X_eeg, y, subjects))
    fit, test = splits[args.fold]
    manifest = json.loads((root / 'reports/audit/released_code_full_v1/outer_folds.json').read_text())['folds'][args.fold]
    assert sorted((int(subjects[i]), int(trial_ids[i])) for i in fit) == sorted(map(tuple, manifest['train']))
    assert sorted((int(subjects[i]), int(trial_ids[i])) for i in test) == sorted(map(tuple, manifest['test']))
    inner_groups = LabelEncoder().fit_transform([f'{d.item()}_{label}' for d, label in zip(domain, y)])
    train_rel, val_rel = next(StratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(X_eeg[fit], y[fit], inner_groups[fit]))
    train_idx, val_idx = fit[train_rel], fit[val_rel]
    train_subjects, val_subjects, test_subjects = map(
        lambda index: sorted(map(int, np.unique(subjects[index]))), [train_idx, val_idx, test])
    assert set(test_subjects).isdisjoint(train_subjects)
    assert set(test_subjects).isdisjoint(val_subjects)
    for name, index in [('train', train_idx), ('validation', val_idx), ('test', test)]:
        assert sorted(np.unique(labels_np[index]).tolist()) == [0, 1, 2, 3, 4], f'{name} lacks a class'

    X_eeg_train, X_eeg_val, X_eeg_test, norm = fn.normalize_physio_signals(
        X_eeg[train_idx], X_eeg[val_idx], X_eeg[test], signal_name='EEG')
    train_ds = MultimodalDomainDataset(X_eeg_train, X_audio[train_idx], X_vision[train_idx],
                                       y[train_idx], domain[train_idx])
    val_ds = MultimodalDomainDataset(X_eeg_val, X_audio[val_idx], X_vision[val_idx],
                                     y[val_idx], domain[val_idx])
    train_loader = StratifiedMultimodalDataLoader(train_ds, args.batch_size, domains_per_batch=5,
                                                  shuffle=True, drop_last=False)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=len(val_ds))
    model = HMultimodalNet(
        eeg_num_electrodes=30, eeg_chunk_size=2000, audio_freq_bins=128, audio_time_frames=1024,
        vision_num_au=35, vision_time_length=603, num_classes=5,
        bnorm_dispersion=bn.BatchNormDispersion.SCALAR, domain_adaptation=True,
        learnable_curvature=True, curvature_lr_scale=1.0, curvature_init=0.5,
        curvature_mode='mean', dropout=0.25, curvature_prior_init=0.3,
        domains=domain.unique(), device=device, dtype=dtype).to(device=device, dtype=dtype)
    initial_curvatures = finite_curvatures(model)
    early = TrackingEarlyStopping(metric='val_loss', higher_is_better=False, patience=20, verbose=True)
    momentum = MomentumBatchNormScheduler(epochs=args.epochs - 10, bs0=args.batch_size,
                                          bs=args.batch_size / 5, tau0=0.85)
    warmup = CurvatureWarmupScheduler(warmup_epochs=5, warmup_scale=0.01,
                                     base_lr_scale=1.0, mode='epoch', verbose=True)
    epoch_timer = EpochTimer()
    trainer = DebugTrainer(max_epochs=args.epochs, min_epochs=70,
                           callbacks=[early, momentum, warmup, epoch_timer],
                           loss=torch.nn.CrossEntropyLoss(), device=device, dtype=dtype,
                           lr=0.001, verify_manifold=True, monitor_curvature=True)
    train_started = time.perf_counter(); trainer.fit(model, train_loader, val_loader)
    training_seconds = time.perf_counter() - train_started
    training_peak_allocated = torch.cuda.max_memory_allocated(device)
    training_peak_reserved = torch.cuda.max_memory_reserved(device)
    for record in trainer.records:
        for key, value in record.items():
            if key != 'epoch' and not np.isfinite(value):
                raise ValueError(f'non-finite recorded metric {key}={value}')
    checkpoint_path = Path(early.tempdir.name) / 'es_state_dict.pt'
    assert checkpoint_path.exists() and early.saved >= 1
    restored = torch.load(checkpoint_path, map_location='cpu')
    checkpoint_restored = all(torch.equal(value.detach().cpu(), restored[name])
                              for name, value in model.state_dict().items())
    if not checkpoint_restored: raise ValueError('early-stopping checkpoint restore mismatch')
    shutil.copy2(checkpoint_path, args.output_dir / 'best_debug_state.pt')
    restored_curvatures = finite_curvatures(model)

    optimizer_assignments = []
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    for index, optimizer in enumerate(trainer.optimizers):
        optimizer_assignments.append({'index': index, 'type': type(optimizer).__name__, 'groups': [
            {'parameter_names': [names[id(parameter)] for parameter in group['params']],
             'parameter_tensors': len(group['params']), 'learning_rate': group['lr'],
             'weight_decay': group.get('weight_decay'), 'stabilize': group.get('stabilize')}
            for group in optimizer.param_groups]})

    prediction_rows = []; subject_metrics = []; adaptation = []
    evaluation_started = time.perf_counter(); torch.cuda.reset_peak_memory_stats(device)
    for subject in test_subjects:
        sfuda_model = copy.deepcopy(model)
        mask_np = subjects[test] == subject
        mask = torch.from_numpy(mask_np)
        ds = MultimodalDomainDataset(X_eeg_test[mask], X_audio[test][mask], X_vision[test][mask],
                                     y[test][mask], domain[test][mask])
        loader = torch.utils.data.DataLoader(ds, batch_size=len(ds))
        pre_logits, truth = predict(sfuda_model, loader, device, dtype)
        before_buffers = {name: value.detach().cpu().clone() for name, value in sfuda_model.state_dict().items()
                          if 'running_' in name}
        # Exact released behavior: features and domain IDs only; labels are not passed.
        sfuda_model.domainadapt_finetune(ds.eeg_features.to(device=device, dtype=dtype),
                                         ds.audio_features.to(device=device, dtype=dtype),
                                         ds.vision_features.to(device=device, dtype=dtype),
                                         ds.domains, None)
        after_buffers = {name: value.detach().cpu().clone() for name, value in sfuda_model.state_dict().items()
                         if 'running_' in name}
        changed_buffers = sorted(name for name in before_buffers
                                 if not torch.equal(before_buffers[name], after_buffers[name]))
        post_logits, truth_again = predict(sfuda_model, loader, device, dtype)
        assert np.array_equal(truth, truth_again)
        released_metrics = trainer.test(sfuda_model, loader, return_contributions=True)
        pred = post_logits.argmax(1); pre_pred = pre_logits.argmax(1)
        ba = balanced_accuracy_score(truth, pred); f1 = f1_score(truth, pred, average='macro')
        if abs(ba - released_metrics['score']) > 1e-12 or abs(f1 - released_metrics['f1_macro']) > 1e-12:
            raise ValueError(f'metric recomputation mismatch for subject {subject}')
        indices = test[mask_np]
        for row, dataset_index in enumerate(indices):
            item = {'fold': args.fold, 'subject': int(subject), 'trial_id': int(trial_ids[dataset_index]),
                    'y_true': int(truth[row]), 'y_pred_pre_adaptation': int(pre_pred[row]),
                    'y_pred': int(pred[row])}
            item.update({f'logit_{i}': float(post_logits[row, i]) for i in range(5)})
            item.update({f'pre_logit_{i}': float(pre_logits[row, i]) for i in range(5)})
            prediction_rows.append(item)
        subject_metrics.append({'subject': int(subject), 'n': len(truth),
                                'balanced_accuracy': float(ba), 'macro_f1': float(f1),
                                'loss': float(released_metrics['loss'])})
        adaptation.append({'subject': int(subject), 'samples': len(ds), 'labels_passed': False,
                           'uses_held_out_features': True, 'changed_running_buffer_count': len(changed_buffers),
                           'changed_running_buffers': changed_buffers})
    evaluation_seconds = time.perf_counter() - evaluation_started
    predictions = pd.DataFrame(prediction_rows).sort_values(['subject', 'trial_id'])
    predictions.to_csv(args.output_dir / 'predictions.csv', index=False)
    pooled_ba = balanced_accuracy_score(predictions.y_true, predictions.y_pred)
    pooled_f1 = f1_score(predictions.y_true, predictions.y_pred, average='macro')
    torch.cuda.synchronize(device)
    result = {
        'status': 'passed', 'label': '5 fps controlled protocol alternative, short debug',
        'command': ' '.join(sys.argv), 'fold': args.fold, 'seed': seed, 'epochs': args.epochs,
        'batch_size': args.batch_size, 'dtype': str(dtype), 'device': str(device),
        'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__,
        'upstream_commit': subprocess_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD']),
        'data': {'train_samples': len(train_idx), 'validation_samples': len(val_idx), 'test_samples': len(test),
                 'train_subjects': train_subjects, 'validation_subjects': val_subjects,
                 'test_subjects': test_subjects,
                 'train_validation_subject_overlap': sorted(set(train_subjects) & set(val_subjects)),
                 'test_overlap_train': sorted(set(test_subjects) & set(train_subjects)),
                 'test_overlap_validation': sorted(set(test_subjects) & set(val_subjects)),
                 'class_counts': {split: np.bincount(labels_np[index], minlength=5).tolist()
                                  for split, index in [('train', train_idx), ('validation', val_idx), ('test', test)]}},
        'optimizer_assignments': optimizer_assignments,
        'effective_weight_decay': 0.001,
        'adam_only': len(optimizer_assignments) == 1 and optimizer_assignments[0]['type'] == 'Adam',
        'unused_std_tensors': sorted(name for name in trainer.missing_gradient_names if name.endswith('_bn.std')),
        'gradient_finite': trainer.gradient_finite,
        'loss': {'finite': all(np.isfinite(trainer.debug_losses)), 'min': min(trainer.debug_losses),
                 'max': max(trainer.debug_losses), 'last': trainer.debug_losses[-1]},
        'curvature': {'initial': initial_curvatures, 'restored': restored_curvatures,
                      'finite_positive': True, 'warmup_effective': warmup.curvature_param_group_idx is not None},
        'manifold_verification': 'passed on every training and prediction forward',
        'checkpoint': {'saves': early.saved, 'best_epoch': early.best_epoch,
                       'restored_exactly': checkpoint_restored,
                       'pre_restore_sha256': early.pre_restore_sha, 'post_restore_sha256': early.post_restore_sha,
                       'saved_path': 'best_debug_state.pt'},
        'epoch_seconds': epoch_timer.seconds, 'training_seconds': training_seconds,
        'evaluation_seconds': evaluation_seconds, 'total_seconds': time.perf_counter() - started,
        'epoch_records': trainer.records,
        'peak_gpu_memory_bytes': {'training_allocated': training_peak_allocated,
                                  'training_reserved': training_peak_reserved,
                                  'evaluation_allocated': torch.cuda.max_memory_allocated(device),
                                  'evaluation_reserved': torch.cuda.max_memory_reserved(device)},
        'test_time_bn_adaptation': {'unlabeled': True, 'transductive': True,
                                    'description': 'All 100 held-out samples from each subject refit that subject domain BN before scoring.',
                                    'subjects': adaptation},
        'subject_metrics_debug_only': subject_metrics,
        'pooled_metrics_debug_only': {'balanced_accuracy': float(pooled_ba), 'macro_f1': float(pooled_f1)},
        'prediction_count': len(predictions), 'metric_recomputation': 'passed',
        'full_baseline_started': False
    }
    if getattr(args, 'baseline', False):
        result.update(label='released-code-compatible baseline', full_baseline_started=True)
        result['subject_metrics'] = result.pop('subject_metrics_debug_only')
        result['pooled_metrics'] = result.pop('pooled_metrics_debug_only')
        result['epochs_completed'] = len(epoch_timer.seconds)
        (args.output_dir / 'best_debug_state.pt').rename(args.output_dir / 'best_state.pt')
        result['checkpoint']['saved_path'] = 'best_state.pt'
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def subprocess_output(command):
    import subprocess
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    with (args.output_dir / 'run.log').open('w') as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
        try:
            result = run(args, root); print('DEBUG VERDICT: PASS'); return 0
        except Exception as exc:
            failure = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc),
                       'traceback': traceback.format_exc(), 'command': ' '.join(sys.argv),
                       'full_baseline_started': False}
            (args.output_dir / 'failure.json').write_text(json.dumps(failure, indent=2) + '\n')
            traceback.print_exc(); print('DEBUG VERDICT: FAIL'); return 1


if __name__ == '__main__': raise SystemExit(main())
