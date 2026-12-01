import sys
import unittest
import tempfile
import json
import copy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.patch_attribution import option_log_probs, deletion_sets, capture_gradients, sha
from analysis import patch_attribution as pa
from src.compressors import MaskedSlotCompressor


class PatchAttributionTests(unittest.TestCase):
    def test_missing_duplicate_or_invalid_interventions_are_rejected(self):
        protocol={'fractions':[.1],'random_repeats':2}
        record={'nopt':2,'npatch':100,'interventions':[
            {'fraction':.1,'kind':k,'rows_key':k,'n_deleted':10,'log_probs':np.log([.7,.3]).tolist()}
            for k in ['high','low','random_0','random_1']]}
        self.assertTrue(hasattr(pa,'validate_interventions'),'complete intervention guard missing')
        pa.validate_interventions(record,protocol)
        for mutation in ['missing','duplicate','budget','nonfinite','invalid_option']:
            bad=copy.deepcopy(record)
            if mutation=='missing':bad['interventions'].pop()
            elif mutation=='duplicate':bad['interventions'][-1]=bad['interventions'][0]
            elif mutation=='budget':bad['interventions'][0]['n_deleted']=9
            elif mutation=='nonfinite':bad['interventions'][0]['log_probs'][0]=float('nan')
            else:bad['interventions'][0]['log_probs'].append(-100)
            with self.assertRaises(ValueError,msg=mutation):pa.validate_interventions(bad,protocol)

    def test_runtime_source_rejects_same_shape_feature_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            feature=root/'source.npy';coords=root/'coords.npy';alternate=root/'other.npy'
            np.save(feature,np.ones((3,4)));np.save(alternate,np.zeros((3,4)));np.save(coords,np.arange(6).reshape(3,2))
            index=root/'index.json'
            index.write_text(json.dumps({'feature_path':str(feature),'coordinate_path':str(coords),
                                         'source_sha256':{str(coords):sha(coords)}}))
            case={'slide_id':'test','index_file':str(index),'index_sha256':sha(index),'feature_sha256':sha(feature)}
            class Store:
                def path(self,sid):return str(alternate)
            self.assertTrue(hasattr(pa,'validate_runtime_source'),'runtime source guard missing')
            with self.assertRaises(ValueError):pa.validate_runtime_source(Store(),case)
            alternate.write_bytes(feature.read_bytes())
            with self.assertRaises(ValueError):pa.validate_runtime_source(Store(),case)

    def test_valid_options_and_fp32(self):
        h = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        w = torch.tensor([[1., 0.], [0., 1.], [100., 100.]])
        lp = option_log_probs(h, w, 2)
        self.assertEqual(lp.dtype, torch.float32)
        self.assertEqual(tuple(lp.shape), (1, 2))
        self.assertTrue(torch.allclose(lp.exp().sum(), torch.tensor(1.)))
        with self.assertRaises(ValueError):
            option_log_probs(h, w, 4)

    def test_equal_budget_padding_and_reproducibility(self):
        score = np.array([3., -1., 2., 0., 999.])
        valid = np.array([1, 1, 1, 1, 0], dtype=bool)
        sets = deletion_sets(score, valid, .5, seed=12, repeats=3)
        self.assertEqual(sets['high'].tolist(), [0, 2])
        self.assertEqual(sets['low'].tolist(), [1, 3])
        other = deletion_sets(score, valid, .5, seed=12, repeats=3)
        for key, rows in sets.items():
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(set(rows)), 2)
            self.assertNotIn(4, rows)
            np.testing.assert_array_equal(rows, other[key])
        with self.assertRaises(ValueError):
            deletion_sets(score, valid, 1., seed=12)

    def test_gradient_matches_finite_difference_and_delete(self):

        x = torch.tensor([[[3., 1.], [-2., 1.], [1., 1.], [500., 500.]]])
        mask = torch.tensor([[1., 1., 1., 0.]])
        def forward(features, gates):
            v = ((features * gates[..., None]).sum(1) / gates.sum(1, keepdim=True))[:, None]
            lp = option_log_probs(v[:, 0], torch.tensor([[1., 0.], [-1., 0.]]), 2)
            return lp, v, v, {}
        result = capture_gradients(forward, x, mask, target=0)
        epsilon = .001
        for i in range(3):
            plus, minus = mask.clone(), mask.clone()
            plus[0, i] += epsilon; minus[0, i] -= epsilon
            numeric = ((forward(x, plus)[0][0, 0] - forward(x, minus)[0][0, 0]) / (2 * epsilon)).item()
            self.assertAlmostEqual(result['gate_gradient'][i], numeric, places=4)
        self.assertEqual(result['gate_gradient'][3], 0.)
        self.assertTrue(np.all(result['feature_gradient'][3] == 0))
        self.assertGreater(result['gate_gradient'][0], 0.)
        self.assertLess(result['gate_gradient'][1], 0.)
        deleted = mask.clone(); deleted[0, 0] = 0
        self.assertGreater(result['log_probs'][0], forward(x, deleted)[0][0, 0])
        self.assertEqual(result['visual_tokens'].shape, result['visual_gradient'].shape)

    def test_real_compressor_binary_mask_equals_physical_removal(self):
        torch.manual_seed(4)
        c = MaskedSlotCompressor(num_slots=3, input_dim=4).eval()
        x = torch.randn(1, 9, 4)
        m = torch.tensor([[1., 0., 1., 1., 0., 1., 0., 1., 1.]])
        a = c(x, m)[0]
        b = c(x[:, m[0].bool()], None)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
