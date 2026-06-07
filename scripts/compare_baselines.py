# -*- coding: utf-8 -*-
"""baseline comparison: all comparison methods for EA-DAGFormer paper protocol.

Methods included:
    itransformer          single-point target-only baseline
    concat_itransformer   single-point naive env concatenation baseline
    dag_itransformer      single-point DAG-HIS env-correlation baseline

This version is designed for full comparison runs:
- all requested methods are supported in one script;
- single-point jobs can run in parallel with --max_parallel_single_runs;
- training logs are written to files only by default, avoiding console lag;
- resume is enabled by default: existing pred/true artifacts are skipped and collected;
- final CSVs are written only after task collection, not continuously as progress CSV.

EA-DAGFormer itself is still from EA-DAGFormer training and can be merged by --compare_to_ea_long.
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

from ea_dagformer_runtime import *

SUPPORTED_METHODS = ['itransformer', 'concat_itransformer', 'dag_itransformer']
SINGLE_METHODS = ['itransformer', 'concat_itransformer', 'dag_itransformer']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--project_root', default='.')
    p.add_argument('--data_input_dir', default='')
    p.add_argument('--results_root', default='')
    p.add_argument('--python', default='')
    p.add_argument('--reuse_results_dir', default='', help='resume/collect from an existing baseline comparison result folder')
    p.add_argument('--points', default='all')
    p.add_argument('--axes', default='x,y,z')
    p.add_argument('--methods', default=','.join(SUPPORTED_METHODS))
    p.add_argument('--compare_to_ea_long', default='', help='optional EA-DAGFormer training allpoints_ea_dagformer_long.csv to merge into final summaries')

    # Speed/stability controls. These do NOT change model architecture or training parameters.
    p.add_argument('--max_parallel_single_runs', type=int, default=4,
                   help='parallel subprocess count for single-point methods. CPU: 3-6 usually OK; GPU OOM: set 1')
    p.add_argument('--resume', type=int, default=1, help='1: skip finished runs if pred/true already exist')
    p.add_argument('--stream_logs', type=int, default=0, help='0: write logs to file only; 1: also print train logs to console')
    p.add_argument('--only_collect', type=int, default=0, help='1: do not train; only collect existing pred/true artifacts')
    p.add_argument('--fail_fast', type=int, default=1, help='1: stop at first failed task; 0: record failures and continue')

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


def parse_methods(text):
    methods = [x.strip().lower() for x in str(text).split(',') if x.strip()]
    bad = [m for m in methods if m not in SUPPORTED_METHODS]
    if bad:
        raise ValueError(f'Unsupported methods: {bad}. Supported={SUPPORTED_METHODS}')
    return methods or list(SUPPORTED_METHODS)


def artifact_ready(run_dir: Path, prefix: str):
    pred = run_dir / f'{prefix}_pred.npy'
    true = run_dir / f'{prefix}_true.npy'
    return pred.exists() and true.exists()


def run_cmd_to_log(cmd, log_path: Path, cwd: Path, stream_logs=False):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['TORCH_DISABLE_DYNAMO'] = '1'
    env.setdefault('PYTHONUNBUFFERED', '1')
    start = time.time()
    if stream_logs:
        with open(log_path, 'w', encoding='utf-8') as f:
            p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', env=env)
            for line in p.stdout:
                print(line, end='')
                f.write(line)
            code = p.wait()
    else:
        with open(log_path, 'w', encoding='utf-8') as f:
            p = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=env)
            code = p.returncode
    return code, time.time() - start


def build_single_tasks(args, py, root, temp_dir, eval_points, axes, methods, out_dir, log_dir, raw_eval):
    tasks = []
    for method in methods:
        if method not in SINGLE_METHODS:
            continue
        for pnt in eval_points:
            for ax in axes:
                cmd, rdir, prefix = single_cmd(args, py, root, temp_dir, pnt, ax, method, out_dir, is_training=1)
                counts = [{'point': pnt, 'axis': ax, 'test_windows': test_window_count(len(raw_eval[pnt]), args.seq_len, args.pred_len)}]
                tasks.append({
                    'method': method, 'point': pnt, 'axis': ax,
                    'cmd': cmd, 'run_dir': rdir, 'prefix': prefix,
                    'log_path': log_dir / f'{method}_{pnt}_{ax}.log',
                    'counts': counts,
                })
    return tasks


def execute_single_task(task, args, root: Path):
    method = task['method']; point = task['point']; axis = task['axis']
    rdir = task['run_dir']; prefix = task['prefix']
    if args.resume and artifact_ready(rdir, prefix):
        return {'ok': True, 'skipped': True, 'task': task, 'seconds': 0.0, 'msg': 'skipped_existing'}
    if args.only_collect:
        if artifact_ready(rdir, prefix):
            return {'ok': True, 'skipped': True, 'task': task, 'seconds': 0.0, 'msg': 'collect_existing'}
        return {'ok': False, 'skipped': False, 'task': task, 'seconds': 0.0, 'msg': 'missing_artifact_in_only_collect'}
    code, secs = run_cmd_to_log(task['cmd'], task['log_path'], root, stream_logs=bool(args.stream_logs))
    if code != 0:
        return {'ok': False, 'skipped': False, 'task': task, 'seconds': secs, 'msg': f'exit_code={code}'}
    if not artifact_ready(rdir, prefix):
        return {'ok': False, 'skipped': False, 'task': task, 'seconds': secs, 'msg': 'finished_but_missing_pred_true'}
    return {'ok': True, 'skipped': False, 'task': task, 'seconds': secs, 'msg': 'trained'}


def collect_task_rows(task):
    return collect_rows_by_counts(task['run_dir'], task['prefix'], task['counts'], task['method'])


def main():
    args = parse_args()
    root = Path(args.project_root).resolve()
    data_dir = Path(args.data_input_dir).resolve() if args.data_input_dir else root / 'data'
    results_root = Path(args.results_root).resolve() if args.results_root else root / 'results'
    py = resolve_python(root, args.python)
    all_points = discover_points(data_dir)
    eval_points = parse_points(args.points, all_points)
    axes = parse_axes(args.axes)
    methods = parse_methods(args.methods)

    if args.reuse_results_dir:
        out_dir = Path(args.reuse_results_dir)
        if not out_dir.is_absolute():
            out_dir = (root / out_dir).resolve()
    else:
        out_dir = results_root / f'baseline_compare_compare_methods_allpoints_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    temp_dir = out_dir / 'temp_inputs'
    log_dir = out_dir / 'logs'
    temp_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    single_task_count = len([m for m in methods if m in SINGLE_METHODS]) * len(eval_points) * len(axes)

    print('=' * 120)
    print('baseline comparison / all comparison methods excluding EA-DAGFormer')
    print(f'Project root: {root}')
    print(f'Data dir: {data_dir}')
    print(f'Results dir: {out_dir}')
    print(f'Points: {len(eval_points)} / discovered {len(all_points)}')
    print(f'Axes: {axes}')
    print(f'Methods: {methods}')
    print(f'Window: {args.seq_len}->{args.pred_len}; epochs={args.train_epochs}; seed={args.seed}')
    print(f'Single-point tasks: {single_task_count}')
    print(f'Parallel single-point runs: {args.max_parallel_single_runs}')
    print(f'Resume: {args.resume}; stream_logs: {args.stream_logs}; only_collect: {args.only_collect}')
    print('No early stopping; final epoch checkpoint is tested.')
    print('=' * 120)

    raw_all = {p: read_point_csv(data_dir, p) for p in all_points}
    raw_eval = {p: raw_all[p] for p in eval_points}

    # Prepare required inputs once. This is cheap and deterministic.
    for pnt, df in raw_all.items():
        for ax in axes:
                prepare_axis_file(df, pnt, ax, temp_dir / f'{pnt}_{ax}_TARGET.csv', with_env=False)
    for pnt, df in raw_eval.items():
        for ax in axes:
            if 'itransformer' in methods:
                prepare_axis_file(df, pnt, ax, temp_dir / f'{pnt}_{ax}_TARGET.csv', with_env=False)
            if 'concat_itransformer' in methods or 'dag_itransformer' in methods:
                prepare_axis_file(df, pnt, ax, temp_dir / f'{pnt}_{ax}_ENV.csv', with_env=True)

    cfg = vars(args).copy()
    cfg.update({'project_root_resolved': str(root), 'data_dir': str(data_dir), 'results_dir': str(out_dir),
                'training_points': all_points, 'eval_points': eval_points, 'axes': axes, 'methods': methods,
                'single_task_count': single_task_count})
    (out_dir / 'baseline_compare_config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

    rows, counts_all, failed = [], [], []


    # Single-point baselines: parallel subprocesses with resume.
    tasks = build_single_tasks(args, py, root, temp_dir, eval_points, axes, methods, out_dir, log_dir, raw_eval)
    if tasks:
        print('\n[2/2] Running single-point comparison tasks...')
        plan = []
        for i, t in enumerate(tasks, 1):
            plan.append({'task_id': i, 'method': t['method'], 'point': t['point'], 'axis': t['axis'],
                         'run_dir': str(t['run_dir']), 'log_path': str(t['log_path'])})
        pd.DataFrame(plan).to_csv(out_dir / 'baseline_compare_single_task_plan.csv', index=False, encoding='utf-8-sig')

        max_workers = max(1, int(args.max_parallel_single_runs))
        done_n = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(execute_single_task, t, args, root): t for t in tasks}
            for fut in as_completed(futures):
                res = fut.result()
                t = res['task']
                done_n += 1
                tag = f"{t['method']} {t['point']} {t['axis']}"
                if res['ok']:
                    status = 'SKIP' if res['skipped'] else 'OK'
                    print(f'[{done_n}/{len(tasks)}] {status} {tag} ({res["msg"]}, {res["seconds"]:.1f}s)')
                    rows.extend(collect_task_rows(t))
                    counts_all.extend([{'method': t['method'], **c} for c in t['counts']])
                else:
                    print(f'[{done_n}/{len(tasks)}] FAIL {tag}: {res["msg"]}; log={t["log_path"]}')
                    failed.append({'method': t['method'], 'point': t['point'], 'axis': t['axis'],
                                   'message': res['msg'], 'log_path': str(t['log_path'])})
                    if args.fail_fast:
                        # futures already submitted; cancel those not started.
                        for f in futures:
                            f.cancel()
                        raise RuntimeError(f'baseline comparison failed at {tag}: {res["msg"]}. See {t["log_path"]}')

    pd.DataFrame(counts_all).to_csv(out_dir / 'baseline_compare_test_window_counts.csv', index=False, encoding='utf-8-sig')
    if failed:
        pd.DataFrame(failed).to_csv(out_dir / 'baseline_compare_failed_tasks.csv', index=False, encoding='utf-8-sig')

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'comparison_methods_long.csv', index=False, encoding='utf-8-sig')

    merged_df = df.copy()
    if args.compare_to_ea_long:
        ea_train = Path(args.compare_to_ea_long)
        if not ea_train.is_absolute():
            ea_train = root / ea_train
        if ea_train.exists():
            edf = pd.read_csv(ea_train)
            merged_df = pd.concat([merged_df, edf], ignore_index=True)
            merged_df.to_csv(out_dir / 'comparison_methods_plus_ea_train_long.csv', index=False, encoding='utf-8-sig')
        else:
            print(f'[WARN] compare_to_ea_long not found: {ea_train}')

    make_summaries(merged_df, out_dir, prefix='allpoints', baseline='itransformer')
    print('\n[DONE] baseline comparison finished.')
    print(f'Results dir: {out_dir}')
    if failed:
        print(f'[WARN] Failed tasks saved to: {out_dir / "baseline_compare_failed_tasks.csv"}')


if __name__ == '__main__':
    main()
