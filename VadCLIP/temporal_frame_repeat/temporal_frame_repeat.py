"""Repeat separated valid feature rows once, then crop back to the valid length."""
import math

import torch

from utils.dataset_augment import UCFAugmentDataset


def repeat_count(length, ratio):
    """Round half up; ratio is measured against the unpadded input length."""
    if not isinstance(length, int) or isinstance(length, bool) or length < 1:
        raise ValueError('length must be a positive integer')
    if not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError('repeat ratio must be finite and in [0, 1)')
    return math.floor(length * ratio + 0.5)


def sample_repeat_positions(length, ratio, min_gap, generator):
    """Uniformly sample feasible sorted K-subsets, with gaps in ORIGINAL coordinates.

    If b is a sorted K-subset of [0, L-(g-1)*(K-1)), then
    i[j] = b[j] + j*(g-1) is a bijection onto the feasible spaced subsets.
    This avoids rejection loops and does not force a periodic selection pattern.
    """
    count = repeat_count(length, ratio)
    if not isinstance(min_gap, int) or isinstance(min_gap, bool) or min_gap < 1:
        raise ValueError('min_gap must be a positive integer')
    if count == 0:
        return torch.empty(0, dtype=torch.long)
    available = length - (min_gap - 1) * (count - 1)
    if available < count:
        raise ValueError(f'Cannot select {count} positions from length {length} with gap {min_gap}')
    base = torch.randperm(available, generator=generator)[:count].sort().values
    return base + torch.arange(count) * (min_gap - 1)


def repeat_and_crop(full, length, positions, crop_side):
    """Return (padded view, source indices) after adjacent insertion and one-sided crop.

    Exactly one copy is inserted AFTER each selected row. ``head`` removes the
    first K rows of the expanded sequence; ``tail`` removes its last K rows.
    Padding is never a candidate, and the returned valid prefix still has L rows.
    """
    length = int(length)
    if full.ndim != 2 or not 1 <= length <= full.shape[0]:
        raise ValueError('Expected [T,D] features with 1 <= valid length <= T')
    if crop_side not in ('head', 'tail'):
        raise ValueError('crop_side must be head or tail')
    if positions.ndim != 1 or positions.dtype != torch.long:
        raise ValueError('positions must be a one-dimensional long tensor')
    if positions.numel() and (
        bool((positions < 0).any()) or bool((positions >= length).any())
        or bool((positions[1:] <= positions[:-1]).any())
    ):
        raise ValueError('positions must be unique, sorted and inside the valid prefix')
    counts = torch.ones(length, dtype=torch.long, device=full.device)
    counts[positions.to(full.device)] += 1
    expanded = torch.repeat_interleave(torch.arange(length, device=full.device), counts)
    source = expanded[-length:] if crop_side == 'head' else expanded[:length]
    augmented = torch.zeros_like(full)
    augmented[:length] = full.index_select(0, source)
    return augmented, source


class TemporalFrameRepeatDataset(UCFAugmentDataset):
    """Always provide original + repeated views; task losses use their mean."""

    def __init__(self, *args, repeat_ratio=.05, repeat_min_gap=4,
                 repeat_crop_side='head', **kwargs):
        super().__init__(*args, **kwargs)
        if self.shift_offset or self.random_shift or self.shift_ratio:
            raise ValueError('Frame repetition requires shift-offset=0 and no random shift/ratio')
        repeat_count(1, repeat_ratio)
        if not isinstance(repeat_min_gap, int) or isinstance(repeat_min_gap, bool) or repeat_min_gap < 1:
            raise ValueError('repeat_min_gap must be a positive integer')
        if repeat_crop_side not in ('head', 'tail'):
            raise ValueError('repeat_crop_side must be head or tail')
        self.repeat_ratio = repeat_ratio
        self.repeat_min_gap = repeat_min_gap
        self.repeat_crop_side = repeat_crop_side
        self._repeat_generator = None

    def __getitem__(self, index):
        if self.test_mode:
            raise ValueError('Use the unchanged evaluation dataset for test videos')
        full, _, label, length, _, _ = super().__getitem__(index)
        if self._repeat_generator is None:
            # Same private seed for each head/tail pair; never advance model/sampler RNG.
            salt = 7919 if self.normal else 104729
            self._repeat_generator = torch.Generator().manual_seed(
                (torch.initial_seed() + salt) % (2**63 - 1))
        positions = sample_repeat_positions(
            int(length), self.repeat_ratio, self.repeat_min_gap, self._repeat_generator)
        augmented, _ = repeat_and_crop(full, length, positions, self.repeat_crop_side)
        eligible = torch.arange(self.clip_dim) < length
        return full, augmented, label, length, length, 0, eligible


def register_repeat_options(parser):
    parser.add_argument('--repeat-ratio', type=float, default=.05)
    parser.add_argument('--repeat-min-gap', type=int, default=4)
    parser.add_argument('--repeat-crop-side', choices=['head', 'tail'], default='head')


def validate_repeat_args(args):
    if args.use_pretrained_model:
        raise ValueError('Train VadCLIP from scratch; pretrained CLIP remains enabled')
    if args.lambda_consistency != 0 or args.lambda_auto != 0:
        raise ValueError('Repetition uses no consistency loss')
    if args.shift_offset != 0 or args.shift_ratio != 0 or args.random_shift or args.shift_ratio_warmup != 0:
        raise ValueError('Repetition uses no shift or shift curriculum')
    repeat_count(1, args.repeat_ratio)
    if not 0 < args.repeat_ratio < 1 or args.repeat_min_gap < 1:
        raise ValueError('Require a positive repeat ratio and minimum gap')
    if args.repeat_crop_side not in ('head', 'tail'):
        raise ValueError('repeat_crop_side must be head or tail')
    if args.skip_shifted_view or not args.augment_task_loss:
        raise ValueError('Every repetition run must average task losses of original + repeated views')
    print('Temporal repetition: ratio', args.repeat_ratio, '| min_gap', args.repeat_min_gap,
          '| crop', args.repeat_crop_side, '| apply_probability=1 | extra_copies_per_position=1',
          '| valid length unchanged; trailing padding excluded from MIL pooling', flush=True)
