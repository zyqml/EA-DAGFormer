import argparse
import os
import random

import numpy as np
import torch


def build_setting(args, iteration):
    parts = [
        args.model_id,
        args.model,
        args.data,
        args.features,
        f"sl{args.seq_len}",
        f"ll{args.label_len}",
        f"pl{args.pred_len}",
        f"dm{args.d_model}",
        f"nh{args.n_heads}",
        f"el{args.e_layers}",
        f"dl{args.d_layers}",
        f"df{args.d_ff}",
        f"seed{args.seed}",
        str(iteration),
    ]
    return "_".join(str(x) for x in parts)


def parse_args():
    parser = argparse.ArgumentParser(description="EA-DAGFormer forecasting runner")
    parser.add_argument("--task_name", type=str, default="long_term_forecast")
    parser.add_argument("--is_training", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--model", type=str, required=True,
                        choices=["iTransformer", "Concat_iTransformer", "DAG_iTransformer", "EA_DAGFormer"])

    parser.add_argument("--data", type=str, default="custom", choices=["custom", "axis_pooled"])
    parser.add_argument("--root_path", type=str, default="./data")
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--features", type=str, default="S", choices=["S", "M", "MS"])
    parser.add_argument("--target", type=str, default="x")
    parser.add_argument("--freq", type=str, default="d")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints")
    parser.add_argument("--axis_eval_points", type=str, default="")

    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--label_len", type=int, default=14)
    parser.add_argument("--pred_len", type=int, default=3)
    parser.add_argument("--enc_in", type=int, default=1)
    parser.add_argument("--dec_in", type=int, default=1)
    parser.add_argument("--c_out", type=int, default=1)

    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--output_attention", action="store_true")
    parser.add_argument("--distil", action="store_true")
    parser.add_argument("--patch_len", type=int, default=16)

    parser.add_argument("--dag_alpha", type=float, default=0.5)
    parser.add_argument("--dag_beta", type=float, default=0.05)
    parser.add_argument("--dag_stride", type=int, default=1)
    parser.add_argument("--dag_patch_len", type=int, default=16)
    parser.add_argument("--dag_fusion_logit", type=float, default=0.0)

    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--itr", type=int, default=1)
    parser.add_argument("--train_epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--des", type=str, default="exp")
    parser.add_argument("--loss", type=str, default="MSE")
    parser.add_argument("--lradj", type=str, default="type1")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--skip_epoch_eval", type=int, default=1)
    parser.add_argument("--run_output_dir", type=str, default="")
    parser.add_argument("--artifact_prefix", type=str, default="")
    parser.add_argument("--inverse", action="store_true")

    parser.add_argument("--use_gpu", type=bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true")
    parser.add_argument("--devices", type=str, default="0")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--augmentation_ratio", type=float, default=0.0)
    parser.add_argument("--seasonal_patterns", type=str, default="Monthly")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        args.device_ids = [int(x) for x in args.devices.split(",")]
        args.gpu = args.device_ids[0]
    if args.run_output_dir:
        args.run_output_dir = os.path.abspath(args.run_output_dir)
        os.makedirs(args.run_output_dir, exist_ok=True)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            setting = build_setting(args, ii)
            exp = Exp_Long_Term_Forecast(args)
            print(f">>>>>>> start training: {setting}")
            exp.train(setting)
            print(f">>>>>>> testing: {setting}")
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        setting = build_setting(args, 0)
        exp = Exp_Long_Term_Forecast(args)
        print(f">>>>>>> testing: {setting}")
        exp.test(setting, test=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
