"""A trained upstream domain BN has distinct train/test buffers on CPU."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('EEG_MOCE_UPSTREAM', ROOT / 'EEG-MoCE'))
sys.path[:0] = [str(ROOT / 'scripts'), str(UPSTREAM)]
from run_geometry_eav import configure_fold_model, load_geometry_checkpoint, sha, write_json


@unittest.skipUnless((UPSTREAM / 'nets/HMultimodalNet.py').exists(), 'pinned EEG-MoCE checkout required')
class GeometryReloadTest(unittest.TestCase):
    def test_trained_state_restores_into_fresh_model(self):
        from nets.HMultimodalNet import HMultimodalNet
        from nets.batchnorm import BatchNormDispersion

        torch.manual_seed(912)
        domains = torch.tensor([0, 0])
        record = {}
        with configure_fold_model(HMultimodalNet, 'adaptive', record):
            model = HMultimodalNet(eeg_chunk_size=2000, domains=domains.unique(),
                                   bnorm_dispersion=BatchNormDispersion.SCALAR,
                                   device=torch.device('cpu'), dtype=torch.float64)
        inputs = [torch.randn(2, *shape, dtype=torch.float64)
                  for shape in ((30, 2000), (128, 1024), (603, 35))]
        opt = model.configure_optimizers(lr=0.001, weight_decay=0.001)
        target = torch.tensor([0, 1])
        scores, _ = model(*inputs, domains)
        torch.nn.functional.cross_entropy(scores, target).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            reference = model(*inputs, domains)[0]
        layer = model.eeg_bn.batchnorm['0']
        self.assertFalse(torch.equal(layer.running_mean, layer.running_mean_test))
        self.assertFalse(torch.equal(layer.running_var, layer.running_var_test))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint = folder / 'best_state.pt'
            torch.save(model.state_dict(), checkpoint)
            write_json(folder / 'summary.json', {'mode': 'adaptive', 'model_config': record,
                                                  'checkpoint': {'saved_path': checkpoint.name}})
            write_json(folder / 'complete.json', {checkpoint.name: sha(checkpoint)})
            restored = load_geometry_checkpoint(folder)
        for key, expected in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], expected, rtol=0, atol=0, msg=key)
        with torch.no_grad():
            torch.testing.assert_close(restored(*inputs, domains)[0], reference, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
