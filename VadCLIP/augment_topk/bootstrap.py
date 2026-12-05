"""Allow both `python train.py` and package imports without changing old code."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / 'src', ROOT / 'temporal_frame_repeat'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
