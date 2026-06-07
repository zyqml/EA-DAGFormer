# -*- coding: utf-8 -*-
"""EA-DAGFormer: Environment-aware iTransformer with DAG-guided historical environmental injection.

Prediction rule:
    The target-history forecast is kept as the main backbone.
    A full DAG branch learns temporal causality and covariate-channel causality.
    For the channel branch, future exogenous states are predicted from history, not taken from test future covariates.
"""

import torch
import torch.nn as nn

from models.method_blocks import TargetForecastCore, _safe_env, _norm_last_dim
from models.ea_dagformer_blocks import FullDAGBranch


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.core = TargetForecastCore(configs)
        env_dim = max(0, int(getattr(configs, 'enc_in', 1)) - 1)
        self.use_env = env_dim > 0
        stride = int(getattr(configs, 'dag_stride', 1) or 1)
        self.branch = FullDAGBranch(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            env_dim=max(1, env_dim),
            patch_len=int(getattr(configs, 'dag_patch_len', getattr(configs, 'patch_len', 16)) or getattr(configs, 'patch_len', 16)),
            stride=stride,
            d_model=configs.d_model,
            d_ff=configs.d_ff,
            n_heads=configs.n_heads,
            e_layers=configs.e_layers,
            dropout=configs.dropout,
            activation=getattr(configs, 'activation', 'gelu'),
            alpha=float(getattr(configs, 'dag_alpha', 0.5)),
            use_future_exog=False,
        ) if self.use_env else None
        self.fusion_logit = nn.Parameter(torch.tensor(float(getattr(configs, 'dag_fusion_logit', 0.0))))
        self.aux_loss = None
        self.aux_loss_weight = float(getattr(configs, 'dag_beta', 0.05))

    def _future_env_norm_for_aux(self, x_dec, env_mean, env_std):
        if x_dec is None or x_dec.size(-1) <= 1:
            return None
        # x_dec is batch_y for EA_DAGFormer in the patched exp file; it contains true env future.
        fut = x_dec[:, -self.pred_len:, :-1]
        if fut.shape[-1] != env_mean.shape[-1]:
            return None
        return (fut - env_mean[:, 0, :].unsqueeze(1)) / env_std[:, 0, :].unsqueeze(1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        y, env = _safe_env(x_enc)
        target_pred, target_norm_pred, _, _, mean, std, _ = self.core(y, x_mark_enc)
        self.aux_loss = None
        if self.branch is None or env is None:
            return target_pred
        y_norm = (y - mean) / std
        env_norm, env_mean, env_std = _norm_last_dim(env)
        future_env_norm = self._future_env_norm_for_aux(x_dec, env_mean, env_std)
        dag_norm, aux = self.branch(y_norm, env_norm, future_env_norm=future_env_norm)
        self.aux_loss = aux
        w = torch.sigmoid(self.fusion_logit)
        final_norm = (1.0 - w) * target_norm_pred + w * dag_norm
        return self.core.denorm(final_norm, mean, std)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
