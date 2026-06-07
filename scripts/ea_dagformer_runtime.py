# -*- coding: utf-8 -*-
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AXES = ['x', 'y', 'z']
ENV_VARS = ['temp', 'rain', 'rh']
COALITIONS = {
    'none': tuple(),
    'temp': ('temp',),
    'rain': ('rain',),
    'rh': ('rh',),
    'temp_rain': ('temp', 'rain'),
    'temp_rh': ('temp', 'rh'),
    'rain_rh': ('rain', 'rh'),
    'all': ('temp', 'rain', 'rh'),
}


def natural_point_key(name):
    m = re.match(r'^JC(\d+)-(\d+)$', str(name))
    if not m:
        return (10**9, 10**9, str(name))
    return (int(m.group(1)), int(m.group(2)), str(name))


def resolve_python(project_root: Path, user_python=''):
    if user_python:
        return str(Path(user_python))
    local = project_root / '.venv' / 'Scripts' / 'python.exe'
    if local.exists():
        return str(local)
    return sys.executable


def discover_points(data_dir: Path):
    pts = []
    for p in data_dir.glob('JC*-*.csv'):
        stem = p.stem
        # skip generated axis input files if data dir is accidentally set to temp_inputs
        if re.match(r'^JC\d+-\d+$', stem):
            pts.append(stem)
    pts = sorted(set(pts), key=natural_point_key)
    if not pts:
        raise FileNotFoundError(f'No JC*-*.csv point files found in {data_dir}')
    return pts


def parse_points(text, all_points):
    if text is None or str(text).strip().lower() in ['', 'all']:
        return list(all_points)
    pts = [x.strip() for x in str(text).split(',') if x.strip()]
    missing = [p for p in pts if p not in set(all_points)]
    if missing:
        raise ValueError(f'Unknown points: {missing}. First available: {all_points[:10]}')
    return pts


def parse_axes(text):
    axes = [x.strip().lower() for x in str(text).split(',') if x.strip()]
    bad = [a for a in axes if a not in AXES]
    if bad:
        raise ValueError(f'Unsupported axes: {bad}')
    return axes or AXES


def read_point_csv(data_dir: Path, point: str):
    p = data_dir / f'{point}.csv'
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    df.columns = [str(c).strip().lstrip('\ufeff') for c in df.columns]
    req = ['date', 'temp', 'rain', 'rh', 'x', 'y', 'z']
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f'{p} missing columns: {miss}. Columns={list(df.columns)}')
    return df


def test_window_count(n_rows, seq_len, pred_len):
    num_test = int(n_rows * 0.2)
    return max(0, num_test - pred_len + 1)


def prepare_axis_file(df, point, axis, out_path: Path, with_env=True, keep_env=None, env_means=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ['date']
    if with_env:
        keep_env = set(ENV_VARS if keep_env is None else keep_env)
        env_df = df[ENV_VARS].copy()
        if env_means is not None:
            for c in ENV_VARS:
                if c not in keep_env:
                    env_df[c] = float(env_means.get(c, df[c].mean()))
        cols_df = pd.concat([df[['date']], env_df, df[[axis]]], axis=1)
    else:
        cols_df = df[['date', axis]].copy()
    cols_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def prepare_manifest(temp_dir: Path, axis: str, points, suffix: str):
    path = temp_dir / f'axis_manifest_{axis}_{suffix.lower()}.csv'
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point', 'csv_path'])
        for p in points:
            w.writerow([p, f'{p}_{axis}_{suffix}.csv'])
    return path.name


def compute_env_means(raw_by_point):
    vals = {k: [] for k in ENV_VARS}
    for df in raw_by_point.values():
        n = len(df)
        ntr = int(n * 0.7)
        for c in ENV_VARS:
            vals[c].append(pd.to_numeric(df[c].iloc[:ntr], errors='coerce'))
    return {c: float(pd.concat(vals[c]).mean()) for c in ENV_VARS}


def metric_dict_from_arrays(pred, true):
    pred = np.asarray(pred).reshape(-1)
    true = np.asarray(true).reshape(-1)
    mse = float(np.mean((pred - true) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(pred - true)))
    denom = float(np.sum(np.abs(true)))
    wmape = float(np.sum(np.abs(pred - true)) / denom * 100.0) if denom > 1e-12 else float('nan')
    acc = float(max(0.0, 100.0 - wmape)) if np.isfinite(wmape) else float('nan')
    sse = float(np.sum((pred - true) ** 2))
    sst = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 1e-12 else float('nan')
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'WMAPE_pct': wmape, 'Accuracy_pct': acc, 'R2': r2}


def _pref(prefix, name):
    return f'{prefix}_{name}' if prefix else name


def load_pred_true(run_dir: Path, prefix: str):
    pred_path = run_dir / _pref(prefix, 'pred.npy')
    true_path = run_dir / _pref(prefix, 'true.npy')
    if not pred_path.exists() or not true_path.exists():
        raise FileNotFoundError(f'Missing pred/true in {run_dir} with prefix={prefix}')
    return np.load(pred_path), np.load(true_path)


def collect_rows_by_counts(run_dir: Path, prefix: str, point_axis_counts, method: str):
    pred, true = load_pred_true(run_dir, prefix)
    rows = []
    pos = 0
    for item in point_axis_counts:
        n = int(item['test_windows'])
        if n <= 0:
            continue
        pp = pred[pos:pos+n]
        tt = true[pos:pos+n]
        pos += n
        met = metric_dict_from_arrays(pp, tt)
        rows.append({'method': method, 'point': item['point'], 'axis': item['axis'], 'windows': n, **met})
    if pos != len(pred):
        print(f'[WARN] collected {pos} windows but pred has {len(pred)} windows for {method}-{prefix}')
    return rows


def run_subprocess(cmd, log_path: Path, cwd: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print('\n' + '=' * 120)
    print(' '.join(str(x) for x in cmd))
    print(f'log -> {log_path}')
    print('=' * 120)
    with open(log_path, 'w', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            print(line, end='')
            f.write(line)
        return p.wait()


def base_run_args(args, py, root, root_path, data_path, model, model_id, features, target, enc_in, dec_in, c_out, run_dir, prefix, des, is_training=1):
    cmd = [
        py, str(root / 'run.py'),
        '--task_name', 'long_term_forecast', '--is_training', str(is_training),
        '--model_id', model_id, '--model', model,
        '--data', 'custom', '--root_path', str(root_path), '--data_path', data_path,
        '--features', features, '--target', target, '--freq', 'd',
        '--seq_len', str(args.seq_len), '--label_len', str(args.label_len), '--pred_len', str(args.pred_len),
        '--enc_in', str(enc_in), '--dec_in', str(dec_in), '--c_out', str(c_out),
        '--d_model', str(args.d_model), '--n_heads', str(args.n_heads), '--e_layers', str(args.e_layers),
        '--d_layers', str(args.d_layers), '--d_ff', str(args.d_ff), '--patch_len', str(args.patch_len),
        '--dropout', str(args.dropout), '--batch_size', str(args.batch_size),
        '--learning_rate', str(args.learning_rate), '--num_workers', str(args.num_workers),
        '--lradj', 'type2', '--train_epochs', str(args.train_epochs), '--des', des,
        '--itr', '1', '--gpu', str(args.gpu), '--inverse', '--seed', str(args.seed),
        '--run_output_dir', str(run_dir), '--artifact_prefix', prefix, '--skip_epoch_eval', str(args.skip_epoch_eval),
        '--dag_alpha', str(args.dag_alpha), '--dag_beta', str(args.dag_beta),
        '--dag_stride', str(args.dag_stride), '--dag_patch_len', str(args.dag_patch_len),
        '--dag_fusion_logit', str(args.dag_fusion_logit),
    ]
    return cmd


def axis_pooled_cmd(args, py, root, temp_dir, axis, method, manifest_name, eval_points, out_dir, is_training=1):
    model = 'EA_DAGFormer'
    features = 'MS'
    enc = 4
    prefix = f'{method}_{axis}'
    run_dir = out_dir / 'runs' / prefix
    cmd = base_run_args(
        args, py, root, temp_dir, manifest_name, model, f'{method.upper()}_{axis.upper()}',
        features, axis, enc, enc, 1, run_dir, prefix,
        f'{method}_axis_shared_all_points', is_training=is_training
    )
    # change data type from custom to axis_pooled
    i = cmd.index('--data') + 1
    cmd[i] = 'axis_pooled'
    if eval_points:
        cmd += ['--axis_eval_points', ','.join(eval_points)]
    return cmd, run_dir, prefix


def single_cmd(args, py, root, temp_dir, point, axis, method, out_dir, is_training=1):
    if method == 'itransformer':
        model, features, enc, suffix = 'iTransformer', 'S', 1, 'TARGET'
    elif method == 'concat_itransformer':
        model, features, enc, suffix = 'Concat_iTransformer', 'MS', 4, 'ENV'
    elif method == 'dag_itransformer':
        model, features, enc, suffix = 'DAG_iTransformer', 'MS', 4, 'ENV'
    else:
        raise ValueError(method)
    data_path = f'{point}_{axis}_{suffix}.csv'
    prefix = f'{method}_{point}_{axis}'
    run_dir = out_dir / 'runs' / prefix
    cmd = base_run_args(
        args, py, root, temp_dir, data_path, model, f'{method.upper()}_{point}_{axis.upper()}',
        features, axis, enc, enc, 1, run_dir, prefix, method, is_training=is_training
    )
    return cmd, run_dir, prefix


def make_summaries(df: pd.DataFrame, out_dir: Path, prefix='selected_points', baseline='itransformer'):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f'{prefix}_all_long.csv', index=False, encoding='utf-8-sig')
    if len(df) == 0:
        return
    num_cols = ['MSE', 'RMSE', 'MAE', 'WMAPE_pct', 'Accuracy_pct', 'R2']
    overall = df.groupby('method')[num_cols].mean().reset_index()
    overall.to_csv(out_dir / f'{prefix}_overall_summary.csv', index=False, encoding='utf-8-sig')
    axis = df.groupby(['method', 'axis'])[num_cols].mean().reset_index()
    axis.to_csv(out_dir / f'{prefix}_axis_mean_compare.csv', index=False, encoding='utf-8-sig')
    methods = list(df['method'].dropna().unique())
    if baseline in methods:
        base = df[df.method == baseline]
        for m in methods:
            if m == baseline:
                continue
            cur = df[df.method == m]
            merged = base.merge(cur, on=['point', 'axis'], suffixes=(f'_{baseline}', f'_{m}'))
            for c in num_cols:
                if c == 'R2' or c == 'Accuracy_pct':
                    merged[f'delta_{c}_{m}_minus_{baseline}'] = merged[f'{c}_{m}'] - merged[f'{c}_{baseline}']
                else:
                    merged[f'improve_{c}_{baseline}_minus_{m}'] = merged[f'{c}_{baseline}'] - merged[f'{c}_{m}']
            merged.to_csv(out_dir / f'{prefix}_compare_{baseline}_vs_{m}.csv', index=False, encoding='utf-8-sig')


def copy_checkpoint(src_run_dir: Path, dst_run_dir: Path, prefix: str):
    src = src_run_dir / _pref(prefix, 'checkpoint.pth')
    if not src.exists():
        raise FileNotFoundError(f'Missing checkpoint: {src}')
    dst_run_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_run_dir / _pref(prefix, 'checkpoint.pth')
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst
