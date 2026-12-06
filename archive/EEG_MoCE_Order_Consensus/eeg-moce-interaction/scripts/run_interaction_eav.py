#!/usr/bin/env python3
"""Train or resume a peer-update attention experiment with the archived EAV protocol."""
import argparse
from contextlib import contextmanager
import fcntl
import sys
from unittest.mock import patch

import run_geometry_eav as archived


MODES = ('upstream', 'one_step', 'two_step', 'query_skip', 'mean_interaction', 'matched_mass', 'order_consensus')
FAMILY = 'peer_update_attention'


@contextmanager
def interaction_model_factory():
    """Select the attention constructor for the duration of one run or reload."""
    from order_consensus_attention import install_interaction_attention
    with patch.object(archived, 'install_fusion', install_interaction_attention):
        yield


def load_interaction_checkpoint(fold_dir, device='cpu'):
    with interaction_model_factory():
        return archived.load_geometry_checkpoint(fold_dir, device)


def provenance(args):
    # All folds use the same original preprocessing, manifests, driver and seed.
    # Only the constructor plug-in and attention implementation differ.
    record = archived.provenance(argparse.Namespace(vision=args.vision, device=args.device, mode='upstream'))
    record.update(mode=args.mode, family=FAMILY)
    for filename in ('run_interaction_eav.py', 'order_consensus_attention.py'):
        path = archived.ROOT / 'scripts' / filename
        record['files'][str(path.relative_to(archived.ROOT))] = archived.sha(path)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--vision', choices=tuple(archived.DRIVERS), default='5fps')
    parser.add_argument('--fold', choices=['all', *map(str, range(10))], default='0',
                        help='Default fold 0, using the original full epoch budget.')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    import torch
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        parser.error('The archived EAV training protocol requires CUDA.')
    record = provenance(args)
    sys.path.insert(0, str(archived.ROOT / 'EEG-MoCE'))
    from nets.HMultimodalNet import HMultimodalNet

    driver = archived.load_driver(args.vision)
    folder = archived.ROOT / 'experiments/eav_interaction' / args.vision / args.mode / 'seed42'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / 'provenance.json'
        if path.exists() and archived.read_json(path) != record:
            raise RuntimeError(f'Existing run uses different inputs, code, or settings: {folder}')
        archived.write_json(path, record)
        folds = range(10) if args.fold == 'all' else [int(args.fold)]
        with interaction_model_factory():
            for fold in folds:
                archived.run_fold(args, driver, HMultimodalNet, folder / f'fold_{fold:02d}', fold)


if __name__ == '__main__':
    main()
