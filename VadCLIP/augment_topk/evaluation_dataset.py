"""Shared feature dataset used by temporal augmentation and matched baselines.

The historical module/class names are retained for existing notebook imports.
Prototype training has been removed.
"""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data

from utils import tools


class UCFPrototypeDataset(data.Dataset):
    def __init__(self, clip_dim, file_path, test_mode, feature_root, normal=False):
        with open(file_path, "r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.feature_root = Path(feature_root)

        if normal and not test_mode:
            self.rows = [row for row in self.rows if row["label"] == "Normal"]
        elif not test_mode:
            self.rows = [row for row in self.rows if row["label"] != "Normal"]

        self.validate_feature_paths()

    def validate_feature_paths(self):
        missing = []
        for row in self.rows:
            feature_path = self.feature_root / row["path"]
            if not feature_path.exists():
                missing.append((row.get("video_id"), row.get("label"), row.get("path")))
        if missing:
            preview = "\n".join(f"  {video_id},{label},{path}" for video_id, label, path in missing[:50])
            extra = "" if len(missing) <= 50 else f"\n  ... and {len(missing) - 50} more"
            raise FileNotFoundError(
                "Missing feature files referenced by list.\n"
                f"feature_root: {self.feature_root}\n"
                f"missing_files: {len(missing)}\n"
                "First missing entries:\n"
                f"{preview}{extra}"
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        feature_path = self.feature_root / row["path"]
        clip_feature = np.load(feature_path)

        if not self.test_mode:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        return torch.tensor(clip_feature), row["label"], clip_length, row["video_id"]
