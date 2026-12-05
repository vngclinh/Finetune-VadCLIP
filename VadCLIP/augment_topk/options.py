"""Six requested combinations only; baseline runs are intentionally unavailable."""
import argparse
import math


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--augmentation', choices=['tail26', 'repeat05'], required=True)
    p.add_argument('--pooling', choices=['temporal', 'soft', 'multi'], required=True)
    p.add_argument('--feature-root', required=True)
    p.add_argument('--train-list', required=True)
    p.add_argument('--test-list', required=True)
    p.add_argument('--gt-path', required=True)
    p.add_argument('--gt-segment-path', required=True)
    p.add_argument('--gt-label-path', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seed', type=int, default=234)
    p.add_argument('--max-epoch', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--eval-steps', type=int, default=1280)
    p.add_argument('--c-temperature', type=float, default=1.0)
    p.add_argument('--a-temperature', type=float, default=1.0)
    p.add_argument('--multi-percentages', nargs='+', type=float, default=[1, 5, 10, 20])
    p.add_argument('--debug-max-steps', type=int, default=0)
    p.add_argument('--runtime-signature', default='', help='Notebook code/data/config signature')
    return p


def validate_args(args):
    for key in ('max_epoch', 'batch_size', 'eval_steps'):
        if getattr(args, key) <= 0:
            raise ValueError(key + ' must be positive')
    if args.num_workers < 0 or args.debug_max_steps < 0:
        raise ValueError('workers/debug steps must be non-negative')
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('LR must be positive and finite')
