# -*- coding: utf-8 -*-
"""
DAG-iTransformer: single-point historical exogenous correlation baseline.

Input protocol: [temp, rain, rh, target] with target as the last channel.
The target-only iTransformer branch is preserved, and a small DAG-HIS branch
models historical correlations between the target token and environmental
history. This is the single-point DAG baseline used for ablation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.alpha = float(getattr(configs, 'dag_alpha', 0.5) or 0.5)
        self.beta = float(getattr(configs, 'dag_beta', 0.05) or 0.05)

        self.target_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.target_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )
        self.target_projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        self.env_value = nn.Linear(configs.seq_len, configs.d_model, bias=False)
        self.env_key = nn.Linear(configs.d_model, configs.d_model, bias=False)
        self.query = nn.Linear(configs.d_model, configs.d_model, bias=False)
        self.env_proj = nn.Linear(configs.d_model, configs.pred_len, bias=True)
        self.fusion_gate = nn.Linear(configs.d_model * 2, 1)
        nn.init.constant_(self.fusion_gate.bias, float(getattr(configs, 'dag_fusion_logit', 0.0) or 0.0))
        self.dropout = nn.Dropout(configs.dropout)

        self.last_dag_env_weights = None
        self.last_dag_gate = None

    def _forecast_target_only(self, target_norm, x_mark_enc):
        enc_out = self.target_embedding(target_norm, x_mark_enc)
        enc_out, _ = self.target_encoder(enc_out, attn_mask=None)
        pred_norm = self.target_projection(enc_out).permute(0, 2, 1)[:, :, :1]
        return pred_norm, enc_out[:, :1, :]

    def _dag_his_delta(self, target_token, env_norm):
        # env_norm: [B, L, E]
        if env_norm is None or env_norm.shape[-1] <= 0:
            z = target_token.new_zeros(target_token.shape[0], self.pred_len, 1)
            return z
        env_tokens = self.env_value(env_norm.permute(0, 2, 1))  # [B, E, d]
        q = self.query(target_token)                            # [B, 1, d]
        k = self.env_key(env_tokens)                            # [B, E, d]
        score = torch.matmul(q, k.transpose(-2, -1)) / (self.d_model ** 0.5)
        weights = torch.softmax(score, dim=-1)                  # [B, 1, E]
        ctx = torch.matmul(weights, env_tokens)                 # [B, 1, d]
        gate = torch.sigmoid(self.fusion_gate(torch.cat([target_token, ctx], dim=-1)))
        delta_norm = self.env_proj(self.dropout(ctx)).permute(0, 2, 1)[:, :, :1]
        self.last_dag_env_weights = weights.detach()
        self.last_dag_gate = gate.detach()
        return self.alpha * self.beta * gate * delta_norm

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # target is always the last channel in MS mode.
        target = x_enc[:, :, -1:]
        env = x_enc[:, :, :-1] if x_enc.shape[-1] > 1 else None

        t_mean = target.mean(1, keepdim=True).detach()
        t_std = torch.sqrt(torch.var(target - t_mean, dim=1, keepdim=True, unbiased=False) + 1e-5)
        target_norm = (target - t_mean) / t_std

        if env is not None and env.shape[-1] > 0:
            e_mean = env.mean(1, keepdim=True).detach()
            e_std = torch.sqrt(torch.var(env - e_mean, dim=1, keepdim=True, unbiased=False) + 1e-5)
            env_norm = (env - e_mean) / e_std
        else:
            env_norm = None

        pred_norm, target_token = self._forecast_target_only(target_norm, x_mark_enc)
        pred_norm = pred_norm + self._dag_his_delta(target_token, env_norm)
        pred = pred_norm * t_std[:, 0:1, :].repeat(1, self.pred_len, 1) + t_mean[:, 0:1, :].repeat(1, self.pred_len, 1)
        return pred

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        raise NotImplementedError('DAG_iTransformer is implemented for forecasting only.')
