"""Preparation, isolated subprocess runs and reports used by all three notebooks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

try:
    from .train import file_hash
except ImportError:
    from train import file_hash


def run_command(command, log_path, cwd):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print('$', ' '.join(str(s) for s in command), flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen([str(s) for s in command], cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Command exited {code}; see {log_path}')


def find_feature_root(input_root, relative_paths):
    """Identify a root using CSV paths, without depending on a dataset slug."""
    candidates = []
    start = Path(input_root)
    for directory, subdirs, _ in os.walk(start):
        path = Path(directory)
        if len(path.relative_to(start).parts) > 9:
            subdirs[:] = []
            continue
        if all((path / relative).is_file() for relative in relative_paths):
            candidates.append(path)
            subdirs[:] = []
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one feature root, found {candidates}. '
                           'Set FEATURE_ROOT explicitly in the notebook config.')
    return candidates[0]


def prepare(runtime_root, input_root, result_root, feature_root=None):
    root, results = Path(runtime_root), Path(result_root)
    results.mkdir(parents=True, exist_ok=True)
    lists = root / 'list'
    rows_by_split = {}
    for split, count in [('train', 16100), ('test', 290)]:
        name = 'ucf_CLIP_rgb_relative.csv' if split == 'train' else 'ucf_CLIP_rgbtest_relative.csv'
        with (lists / name).open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != count:
            raise ValueError(f'{split}: expected {count} rows, got {len(rows)}')
        rows_by_split[split] = rows
    if sum(r['label'] == 'Normal' for r in rows_by_split['train']) != 8000:
        raise ValueError('Training split must contain 8000 Normal and 8100 Abnormal crops')
    feature_root = (Path(feature_root) if feature_root else find_feature_root(input_root,
        [rows_by_split['train'][0]['path'], rows_by_split['test'][0]['path']]))
    inventory = []
    for split, rows in rows_by_split.items():
        missing = [r['path'] for r in rows if not (feature_root / r['path']).is_file()]
        if missing:
            raise FileNotFoundError(f'{split}: {len(missing)} missing features, e.g. {missing[:5]}')
        inventory.extend((split, r['path'], (feature_root / r['path']).stat().st_size) for r in rows)
    for row in rows_by_split['train'][::2000]:
        x = np.load(feature_root / row['path'], mmap_mode='r')
        if x.ndim != 2 or x.shape[1] != 512 or x.shape[0] < 1:
            raise ValueError(f'Expected [L,512] nonempty features: {row["path"]}, {x.shape}')
    run_command([sys.executable, lists / 'make_gt_ucf_relative.py',
        '--feature-root', feature_root,
        '--test-list', lists / 'ucf_CLIP_rgbtest_relative.csv',
        '--annotation', lists / 'Temporal_Anomaly_Annotation.txt',
        '--output-dir', lists], results / 'make_gt.log', root)
    frame_count = sum(np.load(feature_root / r['path'], mmap_mode='r').shape[0] * 16
                      for r in rows_by_split['test'])
    if len(np.load(lists / 'gt_ucf.npy')) != frame_count:
        raise ValueError('Ground truth and feature frame counts differ')
    if any(len(np.load(lists / name, allow_pickle=True)) != 290
           for name in ['gt_segment_ucf.npy', 'gt_label_ucf.npy']):
        raise ValueError('Detection ground truth must contain 290 videos')
    # An attached CLIP checkpoint enables offline use. Otherwise clip.load
    # downloads and validates the official ViT-B/16 checkpoint with Internet On.
    cache = Path.home() / '.cache' / 'clip'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / 'ViT-B-16.pt'
    expected = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
    if not target.exists():
        for directory, _, files in os.walk(input_root):
            if 'ViT-B-16.pt' in files:
                candidate = Path(directory) / 'ViT-B-16.pt'
                if file_hash(candidate) == expected:
                    shutil.copy2(candidate, target)
                    break
    if target.exists() and file_hash(target) != expected:
        raise ValueError('CLIP checkpoint checksum mismatch')
    import torch
    identity = dict(feature_root=str(feature_root),
        feature_inventory_sha256=hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
        feature_sample_sha256={r['path']: file_hash(feature_root / r['path'])
                               for r in rows_by_split['train'][::2000]},
        test_frames=frame_count, torch=torch.__version__, numpy=np.__version__,
        cuda=torch.version.cuda, python=sys.version,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        bundle_sha256=file_hash(root / 'bundle_manifest.json'))
    (results / 'environment_and_data.json').write_text(
        json.dumps(identity, indent=2), encoding='utf-8')
    return feature_root, identity


def build_command(root, features, output, method, augmentation, seed=234,
                  epochs=10, batch_size=64, workers=4, signature='', debug_steps=0):
    root = Path(root)
    return [sys.executable, str(root / 'augment_topk' / 'train.py'),
        '--augmentation', augmentation, '--pooling', method,
        '--feature-root', str(features),
        '--train-list', str(root / 'list' / 'ucf_CLIP_rgb_relative.csv'),
        '--test-list', str(root / 'list' / 'ucf_CLIP_rgbtest_relative.csv'),
        '--gt-path', str(root / 'list' / 'gt_ucf.npy'),
        '--gt-segment-path', str(root / 'list' / 'gt_segment_ucf.npy'),
        '--gt-label-path', str(root / 'list' / 'gt_label_ucf.npy'),
        '--output-dir', str(output), '--seed', str(seed), '--max-epoch', str(epochs),
        '--batch-size', str(batch_size), '--num-workers', str(workers),
        '--runtime-signature', signature, '--debug-max-steps', str(debug_steps)]


def is_completed(output, signature):
    output = Path(output)
    if not output.exists():
        return False
    if not (output / 'completed.json').exists():
        raise RuntimeError(f'Partial output: {output}. Use a new RESULT_ROOT to rerun from scratch.')
    saved_config = json.loads((output / 'config.json').read_text())
    if saved_config.get('runtime_signature') != signature:
        raise RuntimeError(f'Experiment signature changed: {output}. Use a new RESULT_ROOT.')
    record = json.loads((output / 'completed.json').read_text())
    for name, expected in record['artifact_sha256'].items():
        path = output / name
        if not path.is_file() or file_hash(path) != expected:
            raise RuntimeError(f'Completed artifact missing or changed: {path}')
    return True


def run_group(root, features, result_root, identity, method, augmentations,
              seed=234, epochs=10, batch_size=64, workers=4, smoke=True):
    if method not in ('temporal', 'soft', 'multi') or not augmentations or any(
            a not in ('tail26', 'repeat05') for a in augmentations):
        raise ValueError('Only the six approved combinations are available')
    results = Path(result_root)
    for augmentation in augmentations:
        tag = f'{augmentation}_{method}_e{epochs}_s{seed}'
        contract = dict(identity=identity, method=method, augmentation=augmentation,
                        seed=seed, epochs=epochs, batch_size=batch_size, workers=workers)
        signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        output = results / tag
        if is_completed(output, signature):
            print('Verified completed run, skipped:', tag)
            continue
        if shutil.disk_usage(results).free < 4e9:
            raise RuntimeError('Need at least 4 GB free before starting a run')
        if smoke:
            import tempfile
            with tempfile.TemporaryDirectory(prefix='augment_topk_smoke_', dir=results) as tmp:
                run_command(build_command(root, features, Path(tmp) / 'run',
                    method, augmentation, seed, epochs, batch_size, workers,
                    signature, debug_steps=2), results / 'logs' / f'smoke_{tag}.log', root)
        run_command(build_command(root, features, output, method, augmentation,
            seed, epochs, batch_size, workers, signature),
            results / 'logs' / f'train_{tag}.log', root)
        if not is_completed(output, signature):
            raise RuntimeError(f'Run did not complete: {tag}')


def summarize(result_root):
    rows = []
    for path in sorted(Path(result_root).glob('*/summary.json')):
        if not (path.parent / 'completed.json').exists():
            continue
        item = json.loads(path.read_text())
        row = {k: item[k] for k in ('run', 'augmentation', 'pooling', 'seed',
                                    'selected_epoch', 'selected_step')}
        for point in ('selected', 'final'):
            for key, value in item[point].items():
                row[f'{point}_{key}'] = value * 100 if key.startswith(('auc_', 'ap_')) else value
        rows.append(row)
    rows.sort(key=lambda r: r['selected_auc_branch_c'], reverse=True)
    if rows:
        with (Path(result_root) / 'ranked_results_percent.csv').open(
                'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
