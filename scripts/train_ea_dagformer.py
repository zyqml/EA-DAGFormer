# -*- coding: utf-8 -*-
"""EA-DAGFormer training: train EA-DAGFormer once on all discovered monitoring points.

Default protocol: 107 points if present, x/y/z, seq_len=30, pred_len=3, epochs=60, seed=2025.
No early stopping and no progress CSV output.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

from ea_dagformer_runtime import *


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--project_root', default='.')
    p.add_argument('--data_input_dir', default='')
    p.add_argument('--results_root', default='')
    p.add_argument('--python', default='')
    p.add_argument('--points', default='all')
    p.add_argument('--axes', default='x,y,z')
    p.add_argument('--seq_len', type=int, default=30)
    p.add_argument('--label_len', type=int, default=14)
    p.add_argument('--pred_len', type=int, default=3)
    p.add_argument('--patch_len', type=int, default=16)
    p.add_argument('--train_epochs', type=int, default=60)
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--e_layers', type=int, default=2)
    p.add_argument('--d_layers', type=int, default=1)
    p.add_argument('--d_ff', type=int, default=512)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--learning_rate', type=float, default=5e-5)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--skip_epoch_eval', type=int, default=1)
    p.add_argument('--dag_alpha', type=float, default=0.5)
    p.add_argument('--dag_beta', type=float, default=0.05)
    p.add_argument('--dag_stride', type=int, default=1)
    p.add_argument('--dag_patch_len', type=int, default=16)
    p.add_argument('--dag_fusion_logit', type=float, default=0.0)
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.project_root).resolve()
    data_dir = Path(args.data_input_dir).resolve() if args.data_input_dir else root / 'data'
    results_root = Path(args.results_root).resolve() if args.results_root else root / 'results'
    py = resolve_python(root, args.python)
    all_points = discover_points(data_dir)
    points = parse_points(args.points, all_points)
    axes = parse_axes(args.axes)
    out_dir = results_root / f'ea_train_ea_dagformer_allpoints_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    temp_dir = out_dir / 'temp_inputs'
    log_dir = out_dir / 'logs'
    temp_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print('='*120)
    print('EA-DAGFormer training / EA-DAGFormer all-points pooled training')
    print(f'Project root: {root}')
    print(f'Data dir: {data_dir}')
    print(f'Results dir: {out_dir}')
    print(f'Training points discovered: {len(all_points)}')
    print(f'Evaluation points: {len(points)}')
    print(f'Axes: {axes}')
    print(f'Window: {args.seq_len}->{args.pred_len}; epochs={args.train_epochs}; seed={args.seed}')
    print('No early stopping; final epoch checkpoint is tested.')
    print('='*120)

    raw = {p: read_point_csv(data_dir, p) for p in all_points}
    detect_rows = []
    for pnt, df in raw.items():
        row = {'point': pnt, 'selected_for_eval': pnt in set(points), 'rows': len(df)}
        for ax in axes:
            prepare_axis_file(df, pnt, ax, temp_dir / f'{pnt}_{ax}_ENV.csv', with_env=True)
            row[f'{ax}_test_windows'] = test_window_count(len(df), args.seq_len, args.pred_len)
        detect_rows.append(row)
    pd.DataFrame(detect_rows).to_csv(out_dir / 'detected_points.csv', index=False, encoding='utf-8-sig')

    cfg = vars(args).copy()
    cfg.update({'project_root_resolved': str(root), 'data_dir': str(data_dir), 'results_dir': str(out_dir), 'training_points': all_points, 'eval_points': points, 'axes': axes, 'method': 'ea_dagformer'})
    (out_dir / 'ea_train_config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

    rows = []
    for ax in axes:
        manifest = prepare_manifest(temp_dir, ax, all_points, 'ENV')
        counts = [{'point': p, 'axis': ax, 'test_windows': test_window_count(len(raw[p]), args.seq_len, args.pred_len)} for p in points]
        cmd, rdir, prefix = axis_pooled_cmd(args, py, root, temp_dir, ax, 'ea_dagformer', manifest, points, out_dir, is_training=1)
        code = run_subprocess(cmd, log_dir / f'ea_dagformer_{ax}.log', root)
        if code != 0:
            raise RuntimeError(f'EA-DAGFormer failed on axis={ax}; see log {log_dir / f"ea_dagformer_{ax}.log"}')
        rows.extend(collect_rows_by_counts(rdir, prefix, counts, 'ea_dagformer'))

    df = pd.DataFrame(rows)
    make_summaries(df, out_dir, prefix='allpoints')
    print('\n[DONE] EA-DAGFormer training finished.')
    print('Use this path for environmental analysis --ea_train_results_dir:')
    print(out_dir)


if __name__ == '__main__':
    main()
