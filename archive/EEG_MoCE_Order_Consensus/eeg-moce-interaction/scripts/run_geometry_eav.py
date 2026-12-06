#!/usr/bin/env python3
"""Train an opt-in fusion variant with the archived EAV fold and adaptation protocol."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PIN = 'abf2a7ebc82ca0b86cced7914706865262e0ac42'
MODES = ('upstream', 'euclidean', 'hyperbolic', 'fixed', 'static', 'adaptive', 'flat_control')
DRIVERS = {
    '5fps': 'analyses/eav_vision_5fps/run_debug.py',
    'original': 'scripts/run_eav_short_debug.py',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def load_driver(vision):
    spec = importlib.util.spec_from_file_location('eav_fold_protocol', ROOT / DRIVERS[vision])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_fusion(model, mode):
    if mode != 'upstream':
        # Import here so the reference model can be run without loading the extension.
        from geometry_attention import install_geometry_attention
        install_geometry_attention(model, mode)


@contextlib.contextmanager
def configure_fold_model(model_class, mode, record):
    """The archived functions import their model internally. Scope the constructor
    hook to one synchronous fold so their original source and hashes stay intact.
    """
    import torch
    original_init = model_class.__init__

    def init_model(model, **kwargs):
        original_init(model, **kwargs)
        device = torch.device(kwargs['device'])
        cuda_devices = [device] if device.type == 'cuda' else []
        # Extra parameter initialization must not advance the training sampler's RNG.
        with torch.random.fork_rng(devices=cuda_devices):
            install_fusion(model, mode)
        # A device transfer may change Parameter identities in upstream's domain BN.
        # Record parameters on the training device. The driver's identical .to() is a no-op.
        model.to(device=device, dtype=kwargs['dtype'])
        record['model_kwargs'] = {
            key: value for key, value in kwargs.items()
            if key not in {'device', 'domains', 'dtype', 'bnorm_dispersion'}
        }
        record['domains'] = kwargs['domains'].tolist()
        record['dtype'] = str(kwargs['dtype']).removeprefix('torch.')
        record['bnorm_dispersion'] = kwargs['bnorm_dispersion'].name
        record['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        record['trainable_names'] = sorted(n for n, p in model.named_parameters() if p.requires_grad)

    with patch.object(model_class, '__init__', init_model):
        yield


def load_geometry_checkpoint(fold_dir, device='cpu'):
    """Return the restored pre-adaptation model from a completed variant fold."""
    import torch
    sys.path.insert(0, str(ROOT / 'EEG-MoCE'))
    sys.path.insert(0, str(ROOT / 'scripts'))
    from nets import batchnorm as bn
    from nets.HMultimodalNet import HMultimodalNet

    fold_dir = Path(fold_dir)
    saved = read_json(fold_dir / 'summary.json')
    model_record = saved['model_config']
    kwargs = dict(model_record['model_kwargs'])
    dtype = getattr(torch, model_record['dtype'])
    kwargs.update(bnorm_dispersion=bn.BatchNormDispersion[model_record['bnorm_dispersion']],
                  domains=torch.tensor(model_record['domains'], dtype=torch.long),
                  dtype=dtype, device=torch.device(device))
    model = HMultimodalNet(**kwargs)
    install_fusion(model, saved['mode'])
    model.to(device=device, dtype=dtype)
    # Upstream initializes its train/test running statistics with aliased buffers.
    # Training splits them. A fresh CPU model needs separate destinations on reload.
    for layer in model.modules():
        if isinstance(layer, bn.SPDBatchNormImpl):
            layer.running_mean_test = layer.running_mean_test.clone()
            layer.running_var_test = layer.running_var_test.clone()
    file = fold_dir / saved['checkpoint']['saved_path']
    if sha(file) != read_json(fold_dir / 'complete.json')['best_state.pt']:
        raise ValueError(f'Checkpoint digest mismatch in {fold_dir}')
    model.load_state_dict(torch.load(file, map_location=device, weights_only=True), strict=True)
    return model.eval()


def provenance(args):
    import numpy
    import pandas
    import sklearn
    import torch

    checkout = ROOT / 'EEG-MoCE'
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != PIN:
        raise ValueError(f'The EAV protocol uses EEG-MoCE commit {PIN}. Found {commit}.')
    subprocess.run(['git', '-C', str(checkout), 'diff', '--quiet', 'HEAD'], check=True)
    original_audit = ROOT / 'reports/audit/released_code_full_v1'
    files = [Path(__file__).resolve(), ROOT / DRIVERS[args.vision],
             original_audit / 'outer_folds.json', original_audit / 'manifest.jsonl',
             original_audit / 'completion.json']
    if args.vision == '5fps':
        audit = ROOT / 'reports/audit/controlled_5fps_v1'
        files.extend([audit / 'completion.json', audit / 'config.json'])
        conversion = read_json(audit / 'completion.json')
        if (conversion['count'], conversion['subjects'], conversion['folds'], conversion['exclusions']) != (4200, 42, 10, []):
            raise ValueError('The converted 5 fps trial inventory differs from the complete EAV protocol.')
    if args.mode != 'upstream':
        files.append(ROOT / 'scripts/geometry_attention.py')
    return dict(mode=args.mode, vision=args.vision, seed=42, epochs=100, batch_size=50,
                upstream_commit=commit, gpu=torch.cuda.get_device_name(args.device),
                dtype='float64', python=platform.python_version(), numpy=numpy.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, pandas=pandas.__version__,
                sklearn=sklearn.__version__, files={str(p.relative_to(ROOT)): sha(p) for p in files})


def run_fold(args, driver, model_class, folder, index):
    files = ('summary.json', 'best_state.pt', 'predictions.csv')
    if folder.exists():
        receipt = read_json(folder / 'complete.json')
        if set(receipt) != set(files) or any(sha(folder / name) != receipt[name] for name in files):
            raise ValueError(f'Completed fold verification failed at {folder}')
        print(f'Verified {folder}', flush=True)
        return
    temp = Path(tempfile.mkdtemp(prefix=f'.fold_{index:02d}-', dir=folder.parent))
    print(f'Training fold {index}, log: {temp / "run.log"}', flush=True)
    call = argparse.Namespace(fold=index, epochs=100, batch_size=50, device=args.device, output_dir=temp)
    model_record = {}
    with (temp / 'run.log').open('w', buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                with configure_fold_model(model_class, args.mode, model_record):
                    summary = driver.run(call, ROOT)
        except BaseException:
            traceback.print_exc(file=log)
            raise
    assigned = [name for optimizer in summary['optimizer_assignments']
                for group in optimizer['groups'] for name in group['parameter_names']]
    if sorted(assigned) != model_record.pop('trainable_names'):
        raise RuntimeError('Trainable parameters and optimizer assignments differ.')
    summary.update(label='EAV geometry experiment', mode=args.mode, vision=args.vision,
                   model_config=model_record, epochs_completed=len(summary['epoch_seconds']))
    summary.pop('full_baseline_started')
    summary['subject_metrics'] = summary.pop('subject_metrics_debug_only')
    summary['pooled_metrics'] = summary.pop('pooled_metrics_debug_only')
    (temp / summary['checkpoint']['saved_path']).rename(temp / 'best_state.pt')
    summary['checkpoint']['saved_path'] = 'best_state.pt'
    write_json(temp / 'summary.json', summary)
    write_json(temp / 'complete.json', {name: sha(temp / name) for name in files})
    temp.rename(folder)
    print(f'Completed {folder}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--vision', choices=tuple(DRIVERS), default='5fps')
    parser.add_argument('--fold', choices=['all', *map(str, range(10))], default='0',
                        help='Default: a single fold (0), with the full epoch budget.')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    import torch
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        parser.error('The archived training driver requires a CUDA device.')
    record = provenance(args)
    sys.path.insert(0, str(ROOT / 'EEG-MoCE'))
    from nets.HMultimodalNet import HMultimodalNet

    driver = load_driver(args.vision)
    root = ROOT / 'experiments/eav_geometry' / args.vision / args.mode / 'seed42'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / 'provenance.json'
        if path.exists() and read_json(path) != record:
            raise RuntimeError(f'Existing run uses different inputs, code, or settings: {root}')
        write_json(path, record)
        folds = range(10) if args.fold == 'all' else [int(args.fold)]
        for fold in folds:
            run_fold(args, driver, HMultimodalNet, root / f'fold_{fold:02d}', fold)


if __name__ == '__main__':
    main()
