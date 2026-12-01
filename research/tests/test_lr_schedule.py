from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from src import lr_schedule as schedule
except ImportError:
    schedule = None


class LRScheduleTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(schedule, 'opt-in LR schedule is not implemented')

    def test_formal_boundaries_plateau_and_monotone_tail_at_actual_3066_budget(self):
        multiplier = schedule.warmup_stable_cosine_lambda(3066, 100, 1022, .1)
        self.assertEqual(multiplier(0), 0.)
        self.assertEqual(multiplier(50), .5)
        self.assertEqual(multiplier(100), 1.)
        self.assertEqual(multiplier(1022), 1.)
        self.assertAlmostEqual(multiplier(2044), .55)
        self.assertEqual(multiplier(3066), .1)
        self.assertEqual(multiplier(4000), .1)
        self.assertTrue(all(multiplier(step) <= multiplier(step + 1) for step in range(100)))
        self.assertTrue(all(multiplier(step) == 1. for step in range(100, 1023)))
        self.assertTrue(all(multiplier(step) >= multiplier(step + 1) for step in range(1022, 3066)))

        self.assertAlmostEqual(multiplier(100 - 1e-7), 1., places=8)
        self.assertAlmostEqual(multiplier(1022 + 1e-7), 1., places=12)
        self.assertAlmostEqual(multiplier(3066 - 1e-7), .1, places=12)

    def test_parameter_groups_keep_peak_ratio_and_final_floor(self):
        reader, visual = torch.nn.Parameter(torch.ones(())), torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([{'params': [reader], 'lr': 2e-4}, {'params': [visual], 'lr': 1e-4}])
        args = SimpleNamespace(lr_schedule='warmup_stable_cosine', lr_warmup_steps=1,
                               lr_stable_until=2, lr_min_ratio=.1, warmup_ratio=.03)
        scheduler = schedule.build_lr_scheduler(optimizer, args, 6)
        for step in range(7):
            rates = scheduler.get_last_lr()
            self.assertEqual(rates[0], 2 * rates[1])
            if step in (1, 2):
                self.assertEqual(rates, [2e-4, 1e-4])
            if step == 6:
                self.assertAlmostEqual(rates[0], 2e-5)
                self.assertAlmostEqual(rates[1], 1e-5)
            if step < 6:
                optimizer.step(); scheduler.step()

    def test_default_cosine_matches_hf_lr_states_and_optimizer_updates_exactly(self):
        parameters = [torch.nn.Parameter(torch.tensor([1., 2.])), torch.nn.Parameter(torch.tensor([1., 2.]))]
        optimizers = [torch.optim.AdamW([parameter], lr=2e-4) for parameter in parameters]
        args = SimpleNamespace(warmup_ratio=.25)
        schedule.normalize_lr_args(args)
        ours = schedule.build_lr_scheduler(optimizers[0], args, 20)
        reference = get_cosine_schedule_with_warmup(optimizers[1], int(20 * args.warmup_ratio), 20)
        for step in range(21):
            self.assertEqual(ours.get_last_lr(), reference.get_last_lr())
            self.assertEqual(ours.state_dict(), reference.state_dict())
            self.assertTrue(torch.equal(parameters[0], parameters[1]))
            if step < 20:
                for parameter, optimizer, scheduler in zip(parameters, optimizers, (ours, reference)):
                    parameter.grad = torch.tensor([.25, -.5])
                    optimizer.step(); scheduler.step(); optimizer.zero_grad()

    def test_invalid_schedule_boundaries_and_floor_rejected(self):
        for values in ((0, 1, 2, .1), (6, -1, 2, .1), (6, 2, 2, .1), (6, 3, 2, .1),
                       (6, 1, 6, .1), (6, 1, 7, .1), (6, 1, -1, .1),
                       (6, 1, 2, -.1), (6, 1, 2, 1.1), (6, 1, 2, float('nan'))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                schedule.warmup_stable_cosine_lambda(*values)
        multiplier = schedule.warmup_stable_cosine_lambda(6, 0, 2, 0.)
        self.assertEqual(multiplier(0), 1.)
        self.assertEqual(multiplier(6), 0.)

    def test_new_cli_flags_are_opt_in_and_runtime_defaults_are_legacy_cosine(self):
        from train_vqa import get_args
        base = ['train_vqa.py', '--stage', '2', '--train_json', 'unused', '--output_dir', 'unused']
        keys = ('lr_schedule', 'lr_warmup_steps', 'lr_stable_until', 'lr_min_ratio')
        with patch.object(sys, 'argv', base):
            args = get_args()
        self.assertTrue(all(not hasattr(args, key) for key in keys))
        schedule.normalize_lr_args(args)
        self.assertEqual([getattr(args, key) for key in keys], ['cosine', 0, 0, 0.])
        with patch.object(sys, 'argv', base + ['--lr_schedule', 'warmup_stable_cosine',
                '--lr_warmup_steps', '100', '--lr_stable_until', '1022', '--lr_min_ratio', '.1']):
            args = get_args()
        schedule.normalize_lr_args(args)
        self.assertEqual([getattr(args, key) for key in keys], ['warmup_stable_cosine', 100, 1022, .1])


if __name__ == '__main__':
    unittest.main()
