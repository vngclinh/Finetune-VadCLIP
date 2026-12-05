"""Use the exact existing shift/repetition geometry, normalize their tuples."""
try:
    from . import bootstrap
except ImportError:
    import bootstrap

from utils.dataset_augment import UCFAugmentDataset
from temporal_frame_repeat import TemporalFrameRepeatDataset


class TwoViewDataset:
    def __init__(self, visual_length, train_list, label_map, feature_root,
                 augmentation, normal):
        common = dict(clip_dim=visual_length, file_path=train_list,
                      test_mode=False, label_map=label_map,
                      feature_root=feature_root, normal=normal,
                      random_shift=False, shift_ratio=0.0)
        if augmentation == 'tail26':
            self.dataset = UCFAugmentDataset(
                **common, shift_offset=26, shift_direction='tail')
        elif augmentation == 'repeat05':
            self.dataset = TemporalFrameRepeatDataset(
                **common, shift_offset=0, repeat_ratio=0.05,
                repeat_min_gap=4, repeat_crop_side='tail')
        else:
            raise ValueError('Only tail26 and repeat05 are training configurations')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        return item[:5]  # original, augmented, label, length, augmented length
