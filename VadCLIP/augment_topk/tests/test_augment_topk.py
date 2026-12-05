"""Numerical parity, real optimizer steps, dataset geometry and run contracts."""
import ast
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO.parent))
from VadCLIP.augment_topk.losses import (
    PoolingConfig, clas2, clasm, pool_video, two_view_objective,
    text_regularization)
from VadCLIP.augment_topk.topk_pooling import (
    temporal_segment_pool, multi_k_scale_sizes, topk_pool)
from VadCLIP.augment_topk.dataset_adapters import TwoViewDataset
from VadCLIP.augment_topk.train import fit, setup_seed
from VadCLIP.augment_topk.options import make_parser
from VadCLIP.augment_topk.kaggle_runtime import (
    build_command, is_completed, summarize, find_feature_root)


def historical_losses():
    p = REPO / 'src' / 'ucf_train_augment.py'
    nodes = [n for n in ast.parse(p.read_text(encoding='utf-8')).body
             if isinstance(n, ast.FunctionDef) and n.name in ('CLAS2', 'CLASM')]
    scope = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(p), 'exec'), scope)
    return scope['CLAS2'], scope['CLASM']


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.c = torch.randn(3, 32, 1)
        self.a = torch.randn(3, 32, 14)
        self.y = F.one_hot(torch.tensor([0, 2, 5]), 14).float()
        self.lengths = torch.tensor([32, 19, 1])

    def test_mean_matches_historical_loss_values_and_gradients(self):
        old_c, old_a = historical_losses()
        for old, new, logits in [(old_c, clas2, self.c), (old_a, clasm, self.a)]:
            x = logits.clone().requires_grad_()
            a = old(x, self.y, self.lengths, 'cpu')
            ga, = torch.autograd.grad(a, x)
            z = logits.clone().requires_grad_()
            b = new(z, self.y, self.lengths, PoolingConfig('mean'))
            gb, = torch.autograd.grad(b, z)
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(ga, gb, rtol=1e-6, atol=1e-7)

    def test_each_method_ignores_trailing_padding_in_both_losses(self):
        for method in ('temporal', 'soft', 'multi'):
            cfg = PoolingConfig(method)
            c, a = self.c.clone(), self.a.clone()
            for i, length in enumerate(self.lengths):
                c[i, length:] = 100
                a[i, length:] = -100
            torch.testing.assert_close(clas2(c, self.y, self.lengths, cfg),
                                       clas2(self.c, self.y, self.lengths, cfg))
            torch.testing.assert_close(clasm(a, self.y, self.lengths, cfg),
                                       clasm(self.a, self.y, self.lengths, cfg))

    def test_soft_matches_upstream_value_and_gradient(self):
        for branch, data in [('c', torch.sigmoid(self.c[0, :, 0])), ('a', self.a[0])]:
            x, y = data.clone().requires_grad_(), data.clone().requires_grad_()
            actual = pool_video(x, PoolingConfig('soft'), branch)
            expected = topk_pool(y, 3, 'soft', 1.0)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                       torch.autograd.grad(expected.sum(), y)[0])

    def test_temporal_uses_raw_class_logits_and_class_specific_windows(self):
        a = self.a[0].clone().requires_grad_()
        expected = temporal_segment_pool(a, 3, smoothing_kernel=3)
        actual = pool_video(a, PoolingConfig('temporal'), 'a')
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_multi_scales_and_pool_before_classification_loss(self):
        self.assertEqual(multi_k_scale_sizes(256), [3, 13, 26, 52])
        a = self.a[0]
        ks = list(dict.fromkeys(multi_k_scale_sizes(32)))
        expected = torch.stack([a.topk(k, dim=0).values.mean(0) for k in ks]).mean(0)
        torch.testing.assert_close(pool_video(a, PoolingConfig('multi'), 'a'), expected)

    def test_two_view_losses_have_half_weights_and_tv_only_on_original(self):
        for method in ('temporal', 'soft', 'multi'):
            cfg = PoolingConfig(method)
            c0, c1 = self.c.clone().requires_grad_(), (self.c + .2).requires_grad_()
            a0, a1 = self.a.clone().requires_grad_(), (self.a + .3).requires_grad_()
            text = torch.randn(14, 8, requires_grad=True)
            lengths1 = torch.tensor([30, 20, 2])
            result = two_view_objective(text, c0, a0, c1, a1,
                                        self.y, self.lengths, lengths1, cfg)
            expected = .5 * (clas2(c0, self.y, self.lengths, cfg) +
                              clas2(c1, self.y, lengths1, cfg))
            expected = expected + .5 * (clasm(a0, self.y, self.lengths, cfg) +
                                         clasm(a1, self.y, lengths1, cfg))
            expected = expected + text_regularization(text) + result['weighted_tv_a']
            torch.testing.assert_close(result['total'], expected)
            result['total'].backward(retain_graph=True)
            for tensor in (c0, c1, a0, a1, text):
                self.assertTrue(torch.isfinite(tensor.grad).all())
            if method == 'temporal':
                self.assertIsNone(torch.autograd.grad(result['loss_tv_a'], a1,
                                  allow_unused=True, retain_graph=True)[0])
            else:
                self.assertEqual(result['weighted_tv_a'].item(), 0)

    def test_invalid_config_and_lengths_fail(self):
        for kwargs in [dict(method='dual'), dict(c_temperature=0),
                       dict(a_temperature=float('nan')), dict(multi_percentages=())]:
            with self.assertRaises(ValueError):
                PoolingConfig(**kwargs)
        for lengths in [torch.tensor([0, 19, 1]), torch.tensor([33, 19, 1]), self.lengths.float()]:
            with self.assertRaises(ValueError):
                clas2(self.c, self.y, lengths, PoolingConfig())


class DatasetTests(unittest.TestCase):
    def test_reuses_exact_tail_and_repeat_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = np.arange(100 * 512, dtype=np.float32).reshape(100, 512)
            np.save(root / 'sample.npy', original)
            p = root / 'train.csv'
            p.write_text('path,label,video_id\nsample.npy,Normal,sample\n')
            for augmentation in ('tail26', 'repeat05'):
                setup_seed(234)
                wrapped = TwoViewDataset(256, p, {}, root, augmentation, True)
                original_view, augmented, label, length, aug_length = wrapped[0]
                self.assertEqual((label, length), ('Normal', 100))
                self.assertEqual(tuple(augmented.shape), (256, 512))
                if augmentation == 'tail26':
                    self.assertEqual(aug_length, 126)
                    torch.testing.assert_close(augmented[26:126], original_view[:100])
                    self.assertEqual(augmented[:26].count_nonzero().item(), 0)
                else:
                    self.assertEqual(aug_length, 100)
                    self.assertEqual(augmented[100:].count_nonzero().item(), 0)
                    # A source row is identified by its first scalar.
                    source = (augmented[:100, 0] / 512).long()
                    self.assertTrue(bool((source[1:] >= source[:-1]).all()))
                    self.assertGreater(int((source[1:] == source[:-1]).sum()), 0)


class TinyBags(Dataset):
    def __init__(self, label):
        self.label = label
    def __len__(self):
        return 3
    def __getitem__(self, index):
        x = torch.arange(64).reshape(32, 2).float() / 64 + index / 20
        return x, x.flip(0) * 1.2 + .05, self.label, 32, 32


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Linear(2, 1)
        self.a = torch.nn.Linear(2, 2)
        self.text = torch.nn.Parameter(torch.randn(2, 4))
        self.before_forward = []
    def forward(self, x, mask, text, lengths):
        self.before_forward.append(copy.deepcopy(self.state_dict()))
        return self.text, self.c(x), self.a(x)


def tiny_args(output, method='temporal', extra=()):
    return make_parser().parse_args(['--augmentation', 'tail26', '--pooling', method,
        '--feature-root', 'unused', '--train-list', 'unused', '--test-list', 'unused',
        '--gt-path', 'unused', '--gt-segment-path', 'unused', '--gt-label-path', 'unused',
        '--output-dir', str(output), '--batch-size', '1', '--max-epoch', '2',
        '--num-workers', '0', '--eval-steps', '2', '--runtime-signature', 'test', *extra])


class TrainerTests(unittest.TestCase):
    def test_all_methods_do_real_optimizer_updates_without_evaluation_in_smoke(self):
        for method in ('temporal', 'soft', 'multi'):
            with tempfile.TemporaryDirectory() as tmp:
                setup_seed(234)
                model = TinyModel()
                before = model.c.weight.detach().clone()
                args = tiny_args(Path(tmp) / 'run', method, ['--debug-max-steps', '2'])
                result = fit(model, DataLoader(TinyBags('Normal'), batch_size=1),
                    DataLoader(TinyBags('Abuse'), batch_size=1), args,
                    lambda _: self.fail('Smoke must not evaluate'), 'cpu',
                    {'Normal': 'normal', 'Abuse': 'abuse'})
                self.assertTrue(result['smoke'])
                self.assertFalse(torch.equal(before, model.c.weight))
                self.assertFalse((Path(args.output_dir) / 'completed.json').exists())

    def test_selection_rewind_final_and_completed_artifact_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup_seed(234)
            model = TinyModel()
            args = tiny_args(Path(tmp) / 'run')
            scores = iter([.7, .9, .99, .8, .85, .98, .9, .98])
            snapshots = []
            def evaluate(m):
                snapshots.append(copy.deepcopy(m.state_dict()))
                m.eval()
                return dict(auc_branch_c=next(scores), ap_branch_c=.3,
                            auc_branch_a=.8, ap_branch_a=.2, avg_map=8.)
            result = fit(model, DataLoader(TinyBags('Normal'), batch_size=1),
                DataLoader(TinyBags('Abuse'), batch_size=1), args, evaluate, 'cpu',
                {'Normal': 'normal', 'Abuse': 'abuse'})
            self.assertEqual((result['selected_epoch'], result['selected_step']), (1, 3))
            for key in snapshots[1]:
                torch.testing.assert_close(model.before_forward[3][key], snapshots[1][key])
                torch.testing.assert_close(snapshots[-2][key], snapshots[1][key])
                torch.testing.assert_close(snapshots[-1][key], snapshots[5][key])
            self.assertTrue(is_completed(args.output_dir, 'test'))
            with self.assertRaises(RuntimeError):
                is_completed(args.output_dir, 'different')
            rows = summarize(tmp)
            self.assertEqual(rows[0]['selected_auc_branch_c'], 90.)
            self.assertEqual(rows[0]['selected_avg_map'], 8.)
            with self.assertRaises(FileExistsError):
                fit(model, [], [], args, evaluate, 'cpu')
            with (Path(args.output_dir) / 'metrics.csv').open() as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual(len(metrics), 6)
            self.assertEqual(metrics[2]['eval_kind'], 'epoch_end')
            (Path(args.output_dir) / 'model_selected.pth').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                is_completed(args.output_dir, 'test')

    def test_no_baseline_cli_or_run_command(self):
        p = make_parser()
        augmentation_action = next(a for a in p._actions if a.dest == 'augmentation')
        pooling_action = next(a for a in p._actions if a.dest == 'pooling')
        self.assertEqual(augmentation_action.choices, ['tail26', 'repeat05'])
        self.assertEqual(pooling_action.choices, ['temporal', 'soft', 'multi'])
        cmd = build_command('/tmp/root', '/tmp/features', '/tmp/run', 'soft', 'tail26')
        self.assertIn('--runtime-signature', cmd)

    def test_partial_output_is_never_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                is_completed(tmp, 'test')

    def test_feature_discovery_requires_unambiguous_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'dataset' / 'features'
            root.mkdir(parents=True)
            (root / 'test.npy').touch()
            self.assertEqual(find_feature_root(tmp, ['test.npy']), root)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
