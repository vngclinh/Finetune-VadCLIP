"""MIL pooling changes and the two-view objective; no changes to CLIPVAD."""
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F

try:
    from .topk_pooling import topk_pool, temporal_segment_pool, video_topk_size
    from .temporal_smoothness import a_branch_temporal_smoothness
except ImportError:
    from topk_pooling import topk_pool, temporal_segment_pool, video_topk_size
    from temporal_smoothness import a_branch_temporal_smoothness


@dataclass(frozen=True)
class PoolingConfig:
    method: str = 'temporal'
    c_temperature: float = 1.0
    a_temperature: float = 1.0
    multi_percentages: tuple = (1.0, 5.0, 10.0, 20.0)

    def __post_init__(self):
        # mean is a reference for parity tests, never an exposed training run.
        if self.method not in ('mean', 'temporal', 'soft', 'multi'):
            raise ValueError('Unknown pooling method')
        if any(not math.isfinite(t) or t <= 0
               for t in (self.c_temperature, self.a_temperature)):
            raise ValueError('Temperatures must be finite and positive')
        if not self.multi_percentages or any(
                not math.isfinite(p) or not 0 < p <= 100
                for p in self.multi_percentages):
            raise ValueError('Multi-K percentages must be in (0,100]')

    @property
    def tv_weight(self):
        return 0.05 if self.method == 'temporal' else 0.0

    def metadata(self):
        return dict(**asdict(self), c_smoothing_kernel=1,
                    a_smoothing_kernel=3 if self.method == 'temporal' else 1,
                    a_temporal_segment=self.method == 'temporal',
                    a_tv_weight=self.tv_weight, tv_scope='original', start_epoch=1)


def _valid_lengths(logits, lengths):
    if lengths.ndim != 1 or len(lengths) != len(logits):
        raise ValueError('One valid length is required per video')
    if lengths.is_floating_point() or lengths.dtype == torch.bool:
        raise ValueError('Valid lengths must be integers')
    if bool(((lengths < 1) | (lengths > logits.shape[1])).any()):
        raise ValueError('Valid lengths must be in [1,T]')


def pool_video(scores, config, branch):
    """C pools sigmoid probabilities; A pools raw class-wise logits."""
    k = video_topk_size(scores.shape[0])
    if config.method == 'temporal' and branch == 'a':
        return temporal_segment_pool(scores, k, smoothing_kernel=3)
    mode = {'temporal': 'mean', 'multi': 'multi_k'}.get(
        config.method, config.method)
    temperature = config.c_temperature if branch == 'c' else config.a_temperature
    return topk_pool(scores, k, mode, temperature, config.multi_percentages)


def clas2(logits, labels, lengths, config):
    _valid_lengths(logits, lengths)
    scores = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])
    pooled = torch.stack([
        pool_video(scores[i, :int(n)], config, 'c')
        for i, n in enumerate(lengths)
    ])
    # Match historical probability BCE: no new clamp, AMP or loss rescaling.
    return F.binary_cross_entropy(pooled, (1 - labels[:, 0]).to(logits.device))


def clasm(logits, labels, lengths, config):
    _valid_lengths(logits, lengths)
    labels = labels / labels.sum(dim=1, keepdim=True)
    pooled = torch.stack([
        pool_video(logits[i, :int(n)], config, 'a')
        for i, n in enumerate(lengths)
    ])
    return -(labels.to(logits.device) * F.log_softmax(pooled, dim=1)).sum(dim=1).mean()


def text_regularization(text_features):
    normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
    loss = text_features.new_zeros(1)
    for vector in text_features[1:]:
        vector = vector / vector.norm(dim=-1, keepdim=True)
        loss = loss + torch.abs(normal @ vector)
    return loss / (len(text_features) - 1) * 0.1


def two_view_objective(text_features, c_original, a_original, c_augmented,
                       a_augmented, labels, original_lengths, augmented_lengths,
                       config):
    c0 = clas2(c_original, labels, original_lengths, config)
    c1 = clas2(c_augmented, labels, augmented_lengths, config)
    a0 = clasm(a_original, labels, original_lengths, config)
    a1 = clasm(a_augmented, labels, augmented_lengths, config)
    c_loss, a_loss = 0.5 * (c0 + c1), 0.5 * (a0 + a1)
    text_loss = text_regularization(text_features)
    tv = (a_branch_temporal_smoothness(a_original, original_lengths)
          if config.tv_weight else a_original.new_zeros(()))
    weighted_tv = config.tv_weight * tv
    return dict(total=c_loss + a_loss + text_loss + weighted_tv,
                loss_c=c_loss, loss_a=a_loss, loss_text=text_loss,
                loss_c_original=c0, loss_c_augmented=c1,
                loss_a_original=a0, loss_a_augmented=a1,
                loss_tv_a=tv, weighted_tv_a=weighted_tv)
