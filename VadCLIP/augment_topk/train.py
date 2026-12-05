"""Train only the six requested augment/pooling combinations on UCF-Crime."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from . import bootstrap
    from .dataset_adapters import TwoViewDataset
    from .losses import PoolingConfig, two_view_objective
    from .options import make_parser, validate_args
except ImportError:
    import bootstrap
    from dataset_adapters import TwoViewDataset
    from losses import PoolingConfig, two_view_objective
    from options import make_parser, validate_args

from utils.tools import get_batch_label, get_prompt_text

LABEL_MAP = dict(Normal='normal', Abuse='abuse', Arrest='arrest', Arson='arson',
                 Assault='assault', Burglary='burglary', Explosion='explosion',
                 Fighting='fighting', RoadAccidents='roadAccidents', Robbery='robbery',
                 Shooting='shooting', Shoplifting='shoplifting', Stealing='stealing',
                 Vandalism='vandalism')
METRIC_NAMES = ('auc_branch_c', 'ap_branch_c', 'auc_branch_a', 'ap_branch_a',
                'avg_map', 'map_iou_0.1', 'map_iou_0.2', 'map_iou_0.3',
                'map_iou_0.4', 'map_iou_0.5')


def json_save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                              allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def experiment_config(args):
    pooling = PoolingConfig(args.pooling, args.c_temperature, args.a_temperature,
                            tuple(args.multi_percentages))
    return dict(protocol='augment_topk_v1', augmentation=args.augmentation,
                pooling=pooling.metadata(), seed=args.seed, epochs=args.max_epoch,
                batch_size_per_loader=args.batch_size, lr=args.lr,
                scheduler_milestones=[4, 8], scheduler_gamma=0.1,
                optimizer='AdamW', weight_decay=0.01, visual_length=256,
                task_view_reduction='mean', text_loss_copies=1,
                consistency_weight=0.0, amp=False, rewind_each_epoch=True,
                checkpoint_selection='mid_epoch_auc_branch_c',
                eval_steps=args.eval_steps, num_workers=args.num_workers,
                debug_max_steps=args.debug_max_steps,
                runtime_signature=args.runtime_signature,
                tail_offset=26 if args.augmentation == 'tail26' else 0,
                repeat_ratio=0.05 if args.augmentation == 'repeat05' else 0.0,
                repeat_min_gap=4, repeat_crop_side='tail',
                initialization='scratch_vadclip_frozen_pretrained_clip')


def _save_weights(model, path):
    tmp = path.with_suffix('.pth.tmp')
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def print_losses(epoch, totals, count, samples=None, temporal=False):
    """Use the historical epoch/sample-step/loss1/loss2/loss3 console layout."""
    fields = ['epoch:', str(epoch)]
    if samples is not None:
        fields += ['| step:', str(samples)]
    for label, key in [('loss1', 'loss_c'), ('loss2', 'loss_a'), ('loss3', 'loss_text')]:
        fields += [f'| {label}:', f'{totals[key] / count:.8f}']
    if temporal:
        fields += ['| loss_smooth_a:', f'{totals["loss_tv_a"] / count:.8f}',
                   '| weighted_smooth_a:', f'{totals["weighted_tv_a"] / count:.8e}']
    print(' '.join(fields), flush=True)


def fit(model, normal_loader, anomaly_loader, args, evaluate, device,
        label_map=LABEL_MAP):
    """Shared real training loop; evaluate(model) returns named raw-view metrics.

    Epoch-end evaluations only log. Only mid-epoch C AUC selects weights.
    Rewind loads the selected model weights, retaining current optimizer state.
    """
    validate_args(args)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output is not empty: {out}. Choose a new output directory.')
    out.mkdir(parents=True, exist_ok=True)
    config = experiment_config(args)
    config['environment'] = dict(python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    config['input_hashes'] = {
        key: file_hash(getattr(args, key))
        for key in ('train_list', 'test_list', 'gt_path', 'gt_segment_path', 'gt_label_path')
        if Path(getattr(args, key)).is_file()
    }
    json_save(out / 'config.json', config)
    print(json.dumps(config, indent=2), flush=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [4, 8], gamma=0.1)
    pooling = PoolingConfig(args.pooling, args.c_temperature, args.a_temperature,
                            tuple(args.multi_percentages))
    prompts = get_prompt_text(label_map)
    best = None
    global_step = 0
    selected_path, final_path = out / 'model_selected.pth', out / 'model_final.pth'
    steps = min(len(normal_loader), len(anomaly_loader))
    if steps < 1:
        raise ValueError('Each loader needs at least one complete batch')
    columns = ['run', 'augmentation', 'pooling', 'seed', 'epoch', 'step',
               'eval_kind', 'lr', *METRIC_NAMES]
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=columns)
        writer.writeheader()

        def score(epoch, kind):
            nonlocal best
            metrics = {k: float(v) for k, v in evaluate(model).items()}
            if not np.isfinite(list(metrics.values())).all():
                raise FloatingPointError('Evaluation returned a non-finite metric')
            writer.writerow(dict(run=out.name, augmentation=args.augmentation,
                pooling=args.pooling, seed=args.seed, epoch=epoch, step=global_step,
                eval_kind=kind, lr=optimizer.param_groups[0]['lr'],
                **{k: metrics.get(k, '') for k in METRIC_NAMES}))
            metrics_file.flush()
            # The unchanged evaluator already prints AUC1/AP1, AUC2/AP2 and mAP.
            # Preserve named metrics in CSV/JSON without duplicating them as a dict.
            if kind == 'mid_epoch' and (best is None or
                    metrics['auc_branch_c'] > best['metrics']['auc_branch_c']):
                best = dict(epoch=epoch, step=global_step, metrics=metrics)
                _save_weights(model, selected_path)
                json_save(out / 'selected.json', best)
                print(f'[select] new best AUC branch C {metrics["auc_branch_c"]:.6f} '
                      f'at epoch {epoch} step {global_step}', flush=True)
            model.train()
            return metrics

        for epoch in range(1, args.max_epoch + 1):
            model.train()
            normal_iter, anomaly_iter = iter(normal_loader), iter(anomaly_loader)
            totals = {}
            lr = optimizer.param_groups[0]['lr']
            print(f'epoch: {epoch}/{args.max_epoch} | lr: {lr:.10g} | run: {out.name}', flush=True)
            for batch_index in range(steps):
                normal, abnormal = next(normal_iter), next(anomaly_iter)
                original = torch.cat((normal[0], abnormal[0])).to(device)
                augmented = torch.cat((normal[1], abnormal[1])).to(device)
                labels = get_batch_label(list(normal[2]) + list(abnormal[2]),
                                         prompts, label_map).to(device)
                lengths = torch.cat((normal[3], abnormal[3])).to(device)
                augmented_lengths = torch.cat((normal[4], abnormal[4])).to(device)
                n = len(original)
                text, c, a = model(torch.cat((original, augmented)), None, prompts,
                                    torch.cat((lengths, augmented_lengths)))
                parts = two_view_objective(text, c[:n], a[:n], c[n:], a[n:],
                    labels, lengths, augmented_lengths, pooling)
                if not torch.isfinite(parts['total']).all():
                    raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {batch_index}')
                optimizer.zero_grad()
                parts['total'].backward()
                optimizer.step()
                global_step += 1
                for name, value in parts.items():
                    totals[name] = totals.get(name, 0.0) + value.item()
                if global_step == 1:
                    print(f'[step 0] loss1={parts["loss_c"].item():.8f} '
                          f'loss2={parts["loss_a"].item():.8f} '
                          f'loss3={parts["loss_text"].item():.8f}', flush=True)
                # Historical sample-based cadence: i=10 for batch-size 64.
                samples = batch_index * args.batch_size * 2
                if not args.debug_max_steps and samples and samples % args.eval_steps == 0:
                    print_losses(epoch, totals, batch_index + 1, samples,
                                 temporal=args.pooling == 'temporal')
                    score(epoch, 'mid_epoch')
                if args.debug_max_steps and global_step >= args.debug_max_steps:
                    print_losses(epoch, totals, batch_index + 1, samples,
                                 temporal=args.pooling == 'temporal')
                    print(f'Stopped after {global_step} steps (--debug-max-steps).', flush=True)
                    json_save(out / 'smoke.json', dict(steps=global_step,
                        losses={k: v / (batch_index + 1) for k, v in totals.items()}))
                    return dict(smoke=True, steps=global_step)
            print_losses(epoch, totals, steps, temporal=args.pooling == 'temporal')
            scheduler.step()
            if not args.debug_max_steps:
                if epoch == args.max_epoch:
                    _save_weights(model, final_path)  # before the final rewind
                    print('Saved pre-rewind final weights:', final_path, flush=True)
                score(epoch, 'epoch_end')
                if selected_path.exists():
                    model.load_state_dict(torch.load(selected_path, map_location=device, weights_only=True))
    if args.debug_max_steps:
        raise ValueError('Smoke step target exceeds the available training steps')
    if best is None:
        raise RuntimeError('No selected checkpoint. Increase batches or reduce --eval-steps.')
    checkpoint_metrics = {}
    for point, path in (('selected', selected_path), ('final', final_path)):
        print(f'Evaluating {point} checkpoint:', path, flush=True)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        actual = {k: float(v) for k, v in evaluate(model).items()}
        if not np.isfinite(list(actual.values())).all():
            raise FloatingPointError('Saved checkpoint reevaluation returned non-finite metrics')
        checkpoint_metrics[point] = actual
        json_save(out / f'{point}_evaluation.json', actual)
    result = dict(run=out.name, augmentation=args.augmentation, pooling=args.pooling,
                  seed=args.seed, selected_epoch=best['epoch'],
                  selected_step=best['step'], **checkpoint_metrics)
    json_save(out / 'summary.json', result)
    print('Saved best-auc weights:', selected_path, flush=True)
    selected = checkpoint_metrics['selected']
    print('[selected] run', out.name, '| epoch', best['epoch'], '| step', best['step'],
          '| AUC branch C', f'{selected["auc_branch_c"] * 100:.4f}',
          '| AP branch C', f'{selected["ap_branch_c"] * 100:.4f}',
          '| AUC branch A', f'{selected["auc_branch_a"] * 100:.4f}',
          '| avg mAP', f'{selected["avg_map"]:.4f}', flush=True)
    # Hash the artifacts before marking the run complete, so a notebook never
    # silently skips a partial run or weights copied from another configuration.
    artifacts = {p.name: file_hash(p) for p in out.iterdir() if p.is_file()}
    json_save(out / 'completed.json', dict(protocol='augment_topk_v1',
        augmentation=args.augmentation, pooling=args.pooling, seed=args.seed,
        artifact_sha256=artifacts))
    return result


def main():
    args = make_parser().parse_args()
    validate_args(args)
    PoolingConfig(args.pooling, args.c_temperature, args.a_temperature,
                  tuple(args.multi_percentages))
    setup_seed(args.seed)
    # CLIP and full evaluator are lazy so tests do not download any model weights.
    from model import CLIPVAD
    try:
        from .evaluation_dataset import UCFPrototypeDataset
    except ImportError:
        from evaluation_dataset import UCFPrototypeDataset
    from ucf_test_description import test, LAST_METRICS

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loader_args = dict(num_workers=args.num_workers, pin_memory=device == 'cuda')
    if args.num_workers:
        loader_args['persistent_workers'] = True
    normal = DataLoader(TwoViewDataset(256, args.train_list, LABEL_MAP,
        args.feature_root, args.augmentation, True), batch_size=args.batch_size,
        shuffle=True, drop_last=True, **loader_args)
    abnormal = DataLoader(TwoViewDataset(256, args.train_list, LABEL_MAP,
        args.feature_root, args.augmentation, False), batch_size=args.batch_size,
        shuffle=True, drop_last=True, **loader_args)
    test_loader = DataLoader(UCFPrototypeDataset(256, args.test_list, True,
        args.feature_root), batch_size=1, shuffle=False, **loader_args)
    gt, segments, labels = (np.load(args.gt_path),
        np.load(args.gt_segment_path, allow_pickle=True),
        np.load(args.gt_label_path, allow_pickle=True))
    model = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, device)

    def evaluate(current):
        test(current, test_loader, 256, get_prompt_text(LABEL_MAP),
             gt, segments, labels, device)
        return dict(LAST_METRICS)

    started = time.time()
    fit(model, normal, abnormal, args, evaluate, device)
    print(f'Elapsed hours: {(time.time() - started) / 3600:.3f}', flush=True)


if __name__ == '__main__':
    main()
