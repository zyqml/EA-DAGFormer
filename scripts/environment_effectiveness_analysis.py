# -*- coding: utf-8 -*-
"""
environmental analysis / EA-DAGFormer ViaSHAP-inspired environmental coalition analysis

Protocol:
1) no retraining, only checkpoint inference from EA-DAGFormer training;
2) subprocess output is written to log files by default;
3) outputs coalition, Shapley-style phi, V0-V4 variable zones, and E0/E1/E2/E4 engineering zones.
"""

import argparse
import json
import math
import os
import re
import subprocess
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ea_dagformer_runtime import (
    AXES, ENV_VARS, COALITIONS,
    natural_point_key, resolve_python, discover_points, parse_points, parse_axes,
    read_point_csv, test_window_count, prepare_axis_file, prepare_manifest,
    compute_env_means, axis_pooled_cmd, copy_checkpoint, collect_rows_by_counts,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--project_root', default='.')
    p.add_argument('--data_input_dir', default='')
    p.add_argument('--results_root', default='')
    p.add_argument('--python', default='')
    p.add_argument('--ea_train_results_dir', required=True)
    p.add_argument('--mode', choices=['run', 'analyze', 'both'], default='both')
    p.add_argument('--points', default='ea_train')
    p.add_argument('--axes', default='ea_train')
    p.add_argument('--min_abs_phi', type=float, default=1e-12)
    p.add_argument('--weak_mae_rel_threshold', type=float, default=0.01)
    p.add_argument('--weak_wmape_abs_threshold', type=float, default=0.10)
    p.add_argument('--show_commands', type=int, default=0, help='1 prints each subprocess command; default 0 keeps console clean.')

    # These are overwritten from ea_train_config.json when available.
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


def load_ea_train_config(ea_train_dir: Path):
    cfg = ea_train_dir / 'ea_train_config.json'
    if not cfg.exists():
        raise FileNotFoundError(f'Missing EA-DAGFormer training config: {cfg}')
    return json.loads(cfg.read_text(encoding='utf-8'))


def apply_ea_train_config(args, cfg):
    keys = [
        'seq_len', 'label_len', 'pred_len', 'patch_len', 'train_epochs', 'seed',
        'd_model', 'n_heads', 'e_layers', 'd_layers', 'd_ff', 'dropout',
        'batch_size', 'learning_rate', 'num_workers', 'gpu', 'skip_epoch_eval',
        'dag_alpha', 'dag_beta', 'dag_stride', 'dag_patch_len', 'dag_fusion_logit',
    ]
    for k in keys:
        if k in cfg:
            setattr(args, k, cfg[k])
    return args


def run_quiet(cmd, log_path: Path, cwd: Path, show_commands=False):
    """Run subprocess with all output redirected to a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if show_commands:
        print(' '.join(str(x) for x in cmd))
        print('log ->', log_path)
    env = dict(os.environ)
    env['TORCH_DISABLE_DYNAMO'] = '1'
    with open(log_path, 'w', encoding='utf-8', errors='replace') as f:
        f.write('COMMAND:\n')
        f.write(' '.join(str(x) for x in cmd) + '\n\n')
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
    return int(p.returncode)


def coalition_name(vars_tuple):
    ordered = tuple(sorted(vars_tuple, key=ENV_VARS.index))
    for k, v in COALITIONS.items():
        if tuple(v) == ordered:
            return k
    raise KeyError(ordered)


def metric_gain(row_none, row_s, metric):
    # Positive value = better than none.
    if metric in ['MSE', 'RMSE', 'MAE', 'WMAPE_pct']:
        return float(row_none[metric] - row_s[metric])
    if metric in ['Accuracy_pct', 'R2']:
        return float(row_s[metric] - row_none[metric])
    raise ValueError(metric)


def variable_zone(phi_mae, phi_wmape, min_abs):
    weak_mae = max(float(min_abs), 1e-12)
    weak_wmape = max(float(min_abs) * 100.0, 1e-9)
    if abs(phi_mae) <= weak_mae and abs(phi_wmape) <= weak_wmape:
        return 'V0_near_zero'
    if phi_mae > weak_mae and phi_wmape > 0:
        return 'V2_positive_contribution'
    if phi_mae < -weak_mae and phi_wmape < 0:
        return 'V3_negative_interference'
    if phi_mae >= 0 or phi_wmape >= 0:
        return 'V1_weak_or_mixed_positive'
    return 'V4_weak_or_mixed_negative'


def exact_shapley_for_task(part, min_abs_phi):
    d = {r['coalition']: r for _, r in part.iterrows()}
    missing = sorted(set(COALITIONS) - set(d))
    if missing:
        first = part[['point', 'axis']].iloc[0].to_dict()
        raise RuntimeError(f'Missing coalitions {missing} for {first}')

    metrics = ['MAE', 'RMSE', 'WMAPE_pct', 'R2']
    out = []
    n = len(ENV_VARS)
    for var in ENV_VARS:
        others = [v for v in ENV_VARS if v != var]
        phi = {m: 0.0 for m in metrics}
        for r in range(len(others) + 1):
            for s in combinations(others, r):
                s = tuple(s)
                sp = tuple(list(s) + [var])
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                k0 = coalition_name(s)
                k1 = coalition_name(sp)
                for m in metrics:
                    phi[m] += w * (metric_gain(d['none'], d[k1], m) - metric_gain(d['none'], d[k0], m))
        out.append({
            'point': d['none']['point'],
            'axis': d['none']['axis'],
            'env_var': var,
            'phi_MAE': phi['MAE'],
            'phi_RMSE': phi['RMSE'],
            'phi_WMAPE_pct': phi['WMAPE_pct'],
            'phi_R2': phi['R2'],
            'var_effect_zone': variable_zone(phi['MAE'], phi['WMAPE_pct'], min_abs_phi),
            'all_env_MAE_gain': metric_gain(d['none'], d['all'], 'MAE'),
            'all_env_R2_gain': metric_gain(d['none'], d['all'], 'R2'),
        })
    return out


def section_id(point):
    m = re.match(r'^JC(\d+)-', str(point))
    return int(m.group(1)) if m else np.nan


def classify_engineering_zones(comp, args):
    comp = comp.copy()
    denom = comp['MAE_none'].abs().replace(0, np.nan)
    comp['MAE_improve_pct_all_vs_none'] = comp['MAE_gain_all_vs_none'] / denom * 100.0
    rel = comp['MAE_gain_all_vs_none'] / denom
    wm = comp['WMAPE_pct_gain_all_vs_none']

    comp['prelim_env_effect_zone'] = 'E0_environment_ineffective'
    comp.loc[(rel < -args.weak_mae_rel_threshold) & (wm < -args.weak_wmape_abs_threshold), 'prelim_env_effect_zone'] = 'E4_environment_interference'
    comp.loc[(rel > args.weak_mae_rel_threshold) & (wm > args.weak_wmape_abs_threshold), 'prelim_env_effect_zone'] = 'E1_weak_environment_assisted'

    sens = {}
    for p, sub in comp.groupby('point'):
        zones = set(sub['prelim_env_effect_zone'])
        sens[p] = ('E1_weak_environment_assisted' in zones) and bool({'E0_environment_ineffective', 'E4_environment_interference'} & zones)
    comp['is_direction_sensitive_point'] = comp['point'].map(sens).astype(bool)
    comp['env_effect_zone'] = comp['prelim_env_effect_zone']
    mask = comp['is_direction_sensitive_point'] & (comp['prelim_env_effect_zone'] == 'E1_weak_environment_assisted')
    comp.loc[mask, 'env_effect_zone'] = 'E2_direction_sensitive'
    comp['section'] = comp['point'].apply(section_id)
    return comp


def run_coalitions(args, root, data_dir, ea_train_dir, out_dir, py, train_points, eval_points, axes):
    raw = {p: read_point_csv(data_dir, p) for p in train_points}
    env_means = compute_env_means(raw)
    (out_dir / 'neutral_env_train_means.json').write_text(json.dumps(env_means, ensure_ascii=False, indent=2), encoding='utf-8')

    all_rows = []
    total_jobs = len(COALITIONS) * len(axes)
    job = 0
    for cname, keep_env in COALITIONS.items():
        coal_rows = []
        ctemp = out_dir / 'temp_inputs' / f'coalition_{cname}'
        ctemp.mkdir(parents=True, exist_ok=True)
        for p, df in raw.items():
            for ax in axes:
                prepare_axis_file(df, p, ax, ctemp / f'{p}_{ax}_ENV.csv', with_env=True, keep_env=keep_env, env_means=env_means)

        for ax in axes:
            job += 1
            print(f'[environmental analysis] coalition={cname:<10s} axis={ax} ({job}/{total_jobs})')
            manifest = prepare_manifest(ctemp, ax, train_points, 'ENV')
            counts = [{'point': p, 'axis': ax, 'test_windows': test_window_count(len(raw[p]), args.seq_len, args.pred_len)} for p in eval_points]
            prefix = f'ea_dagformer_{ax}'
            src_run_dir = ea_train_dir / 'runs' / prefix
            dst_run_dir = out_dir / 'runs' / f'{cname}_{prefix}'
            copy_checkpoint(src_run_dir, dst_run_dir, prefix)

            cmd, _default_run_dir, _prefix = axis_pooled_cmd(
                args, py, root, ctemp, ax, 'ea_dagformer', manifest, eval_points, out_dir, is_training=0
            )
            # Force outputs to coalition-specific run dir.
            cmd[cmd.index('--run_output_dir') + 1] = str(dst_run_dir)
            code = run_quiet(cmd, out_dir / 'logs' / f'coalition_{cname}_{ax}.log', root, show_commands=bool(args.show_commands))
            if code != 0:
                raise RuntimeError(f'Coalition inference failed: coalition={cname}, axis={ax}. See log: {out_dir / "logs" / f"coalition_{cname}_{ax}.log"}')
            rows = collect_rows_by_counts(dst_run_dir, prefix, counts, 'ea_dagformer')
            for r in rows:
                r['coalition'] = cname
                r['env_vars'] = '+'.join(keep_env) if keep_env else 'none'
            coal_rows.extend(rows)
            all_rows.extend(rows)
        pd.DataFrame(coal_rows).to_csv(out_dir / f'coalition_{cname}_long.csv', index=False, encoding='utf-8-sig')

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / 'env_analysis_all_coalition_metrics_long.csv', index=False, encoding='utf-8-sig')
    return df


def analyze_results(out_dir: Path, args):
    p = out_dir / 'env_analysis_all_coalition_metrics_long.csv'
    if p.exists():
        all_df = pd.read_csv(p)
    else:
        dfs = []
        for cname in COALITIONS:
            cp = out_dir / f'coalition_{cname}_long.csv'
            if not cp.exists():
                raise FileNotFoundError(cp)
            dfs.append(pd.read_csv(cp))
        all_df = pd.concat(dfs, ignore_index=True)
        all_df.to_csv(p, index=False, encoding='utf-8-sig')

    shap_rows = []
    for _, sub in all_df.groupby(['point', 'axis']):
        shap_rows.extend(exact_shapley_for_task(sub, args.min_abs_phi))
    shap = pd.DataFrame(shap_rows)
    shap.to_csv(out_dir / 'env_shapley_by_point_axis_variable.csv', index=False, encoding='utf-8-sig')

    axis_sum = shap.groupby(['axis', 'env_var']).agg(
        count=('point', 'count'),
        phi_MAE_mean=('phi_MAE', 'mean'),
        phi_RMSE_mean=('phi_RMSE', 'mean'),
        phi_WMAPE_pct_mean=('phi_WMAPE_pct', 'mean'),
        phi_R2_mean=('phi_R2', 'mean'),
        positive_phi_MAE_rate_pct=('phi_MAE', lambda s: float((s > 0).mean() * 100.0)),
        positive_phi_WMAPE_rate_pct=('phi_WMAPE_pct', lambda s: float((s > 0).mean() * 100.0)),
    ).reset_index()
    axis_sum.to_csv(out_dir / 'env_shapley_axis_variable_summary.csv', index=False, encoding='utf-8-sig')

    overall = shap.groupby('env_var').agg(
        count=('point', 'count'),
        phi_MAE_mean=('phi_MAE', 'mean'),
        phi_RMSE_mean=('phi_RMSE', 'mean'),
        phi_WMAPE_pct_mean=('phi_WMAPE_pct', 'mean'),
        phi_R2_mean=('phi_R2', 'mean'),
        positive_phi_MAE_rate_pct=('phi_MAE', lambda s: float((s > 0).mean() * 100.0)),
        positive_phi_WMAPE_rate_pct=('phi_WMAPE_pct', lambda s: float((s > 0).mean() * 100.0)),
    ).reset_index()
    overall.to_csv(out_dir / 'env_shapley_variable_overall_summary.csv', index=False, encoding='utf-8-sig')

    shap.groupby(['env_var', 'var_effect_zone']).size().reset_index(name='count').to_csv(
        out_dir / 'env_variable_effectiveness_zone_summary.csv', index=False, encoding='utf-8-sig'
    )

    none = all_df[all_df['coalition'] == 'none']
    full = all_df[all_df['coalition'] == 'all']
    comp = none.merge(full, on=['point', 'axis'], suffixes=('_none', '_all'))
    comp['MAE_gain_all_vs_none'] = comp['MAE_none'] - comp['MAE_all']
    comp['RMSE_gain_all_vs_none'] = comp['RMSE_none'] - comp['RMSE_all']
    comp['WMAPE_pct_gain_all_vs_none'] = comp['WMAPE_pct_none'] - comp['WMAPE_pct_all']
    comp['R2_gain_all_vs_none'] = comp['R2_all'] - comp['R2_none']
    comp = classify_engineering_zones(comp, args)

    keep = [
        'point', 'section', 'axis', 'env_effect_zone', 'prelim_env_effect_zone', 'is_direction_sensitive_point',
        'MAE_gain_all_vs_none', 'RMSE_gain_all_vs_none', 'WMAPE_pct_gain_all_vs_none', 'R2_gain_all_vs_none',
        'MAE_improve_pct_all_vs_none', 'MAE_none', 'MAE_all', 'WMAPE_pct_none', 'WMAPE_pct_all', 'R2_none', 'R2_all'
    ]
    comp[keep].to_csv(out_dir / 'env_effectiveness_zone_summary_by_point_axis.csv', index=False, encoding='utf-8-sig')
    comp[keep].to_csv(out_dir / 'all_vs_none_delta_by_point_axis.csv', index=False, encoding='utf-8-sig')

    zone = comp.groupby('env_effect_zone').agg(
        count=('point', 'count'),
        MAE_gain_mean=('MAE_gain_all_vs_none', 'mean'),
        RMSE_gain_mean=('RMSE_gain_all_vs_none', 'mean'),
        WMAPE_pct_gain_mean=('WMAPE_pct_gain_all_vs_none', 'mean'),
        R2_gain_mean=('R2_gain_all_vs_none', 'mean'),
        MAE_improve_pct_mean=('MAE_improve_pct_all_vs_none', 'mean'),
    ).reset_index()
    zone['rate_pct'] = zone['count'] / zone['count'].sum() * 100.0
    zone.to_csv(out_dir / 'env_effectiveness_zone_count_summary.csv', index=False, encoding='utf-8-sig')

    comp.groupby('axis').agg(
        count=('point', 'count'),
        MAE_gain_mean=('MAE_gain_all_vs_none', 'mean'),
        RMSE_gain_mean=('RMSE_gain_all_vs_none', 'mean'),
        WMAPE_pct_gain_mean=('WMAPE_pct_gain_all_vs_none', 'mean'),
        R2_gain_mean=('R2_gain_all_vs_none', 'mean'),
        E0_rate_pct=('env_effect_zone', lambda s: float((s == 'E0_environment_ineffective').mean() * 100.0)),
        E1_rate_pct=('env_effect_zone', lambda s: float((s == 'E1_weak_environment_assisted').mean() * 100.0)),
        E2_rate_pct=('env_effect_zone', lambda s: float((s == 'E2_direction_sensitive').mean() * 100.0)),
        E4_rate_pct=('env_effect_zone', lambda s: float((s == 'E4_environment_interference').mean() * 100.0)),
    ).reset_index().to_csv(out_dir / 'env_effect_axis_summary.csv', index=False, encoding='utf-8-sig')

    comp.groupby('section').agg(
        count=('point', 'count'),
        MAE_gain_mean=('MAE_gain_all_vs_none', 'mean'),
        RMSE_gain_mean=('RMSE_gain_all_vs_none', 'mean'),
        WMAPE_pct_gain_mean=('WMAPE_pct_gain_all_vs_none', 'mean'),
        R2_gain_mean=('R2_gain_all_vs_none', 'mean'),
        E0_rate_pct=('env_effect_zone', lambda s: float((s == 'E0_environment_ineffective').mean() * 100.0)),
        E1_rate_pct=('env_effect_zone', lambda s: float((s == 'E1_weak_environment_assisted').mean() * 100.0)),
        E2_rate_pct=('env_effect_zone', lambda s: float((s == 'E2_direction_sensitive').mean() * 100.0)),
        E4_rate_pct=('env_effect_zone', lambda s: float((s == 'E4_environment_interference').mean() * 100.0)),
    ).reset_index().sort_values('section').to_csv(out_dir / 'env_effect_section_summary.csv', index=False, encoding='utf-8-sig')

    all_df.groupby(['coalition', 'axis']).agg(
        count=('point', 'count'),
        MAE_mean=('MAE', 'mean'), RMSE_mean=('RMSE', 'mean'), WMAPE_pct_mean=('WMAPE_pct', 'mean'),
        Accuracy_pct_mean=('Accuracy_pct', 'mean'), R2_mean=('R2', 'mean')
    ).reset_index().to_csv(out_dir / 'coalition_axis_summary.csv', index=False, encoding='utf-8-sig')

    all_df.groupby('coalition').agg(
        count=('point', 'count'),
        MAE_mean=('MAE', 'mean'), RMSE_mean=('RMSE', 'mean'), WMAPE_pct_mean=('WMAPE_pct', 'mean'),
        Accuracy_pct_mean=('Accuracy_pct', 'mean'), R2_mean=('R2', 'mean')
    ).reset_index().to_csv(out_dir / 'coalition_overall_summary.csv', index=False, encoding='utf-8-sig')

    dom = shap.sort_values(['point', 'axis', 'phi_MAE'], ascending=[True, True, False]).groupby(['point', 'axis']).head(1)
    dom.rename(columns={'env_var': 'dominant_env_var'}).to_csv(out_dir / 'dominant_env_by_point_axis.csv', index=False, encoding='utf-8-sig')


def main():
    args = parse_args()
    root = Path(args.project_root).resolve()
    data_dir = Path(args.data_input_dir).resolve() if args.data_input_dir else root / 'data'
    results_root = Path(args.results_root).resolve() if args.results_root else root / 'results'
    ea_train_dir = Path(args.ea_train_results_dir)
    if not ea_train_dir.is_absolute():
        ea_train_dir = root / ea_train_dir
    ea_train_dir = ea_train_dir.resolve()

    cfg = load_ea_train_config(ea_train_dir)
    args = apply_ea_train_config(args, cfg)
    train_points = sorted(cfg.get('training_points') or discover_points(data_dir), key=natural_point_key)
    if str(args.points).strip().lower() in ['ea_train', 'ea']:
        eval_points = sorted(cfg.get('eval_points') or train_points, key=natural_point_key)
    else:
        eval_points = parse_points(args.points, train_points)
    if str(args.axes).strip().lower() in ['ea_train', 'ea']:
        axes = cfg.get('axes') or AXES
    else:
        axes = parse_axes(args.axes)

    py = resolve_python(root, args.python)
    out_dir = results_root / f'env_analysis_ea_dagformer_viashap_env_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 120)
    print('environmental analysis / EA-DAGFormer ViaSHAP-inspired environmental analysis')
    print(f'EA-DAGFormer training dir: {ea_train_dir}')
    print(f'Results dir: {out_dir}')
    print(f'Points: {len(eval_points)}; axes={axes}')
    print('No retraining: loads EA-DAGFormer training checkpoints and runs quiet coalition inference.')
    print('Console output is compact; detailed run.py logs are saved under logs/.')
    print('=' * 120)

    (out_dir / 'env_analysis_config.json').write_text(json.dumps({
        **vars(args),
        'ea_train_results_dir_resolved': str(ea_train_dir),
        'results_dir': str(out_dir),
        'training_points': train_points,
        'eval_points': eval_points,
        'axes': axes,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    if args.mode in ['run', 'both']:
        run_coalitions(args, root, data_dir, ea_train_dir, out_dir, py, train_points, eval_points, axes)
    if args.mode in ['analyze', 'both']:
        analyze_results(out_dir, args)

    print('\n[DONE] environmental analysis finished.')
    print(out_dir)


if __name__ == '__main__':
    main()
