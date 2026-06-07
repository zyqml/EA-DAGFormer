# -*- coding: utf-8 -*-
"""Shared target-history iTransformer blocks used by EA-DAGFormer."""

import torch
import torch.nn as nn

from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


_EPS = 1e-5


def _safe_env(x_enc: torch.Tensor):
    """Return (target, env). Target is always the last variate."""
    y = x_enc[:, :, -1:]
    env = x_enc[:, :, :-1] if x_enc.size(-1) > 1 else None
    return y, env


def _norm_last_dim(x: torch.Tensor):
    mean = x.mean(1, keepdim=True).detach()
    std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + _EPS).detach()
    return (x - mean) / std, mean, std


def _corr_score(target_norm: torch.Tensor, env_norm: torch.Tensor):
    """
    Sample-wise absolute Pearson-like score between target and each env channel.
    target_norm: [B,L,1], env_norm: [B,L,E]
    return: [B,E]
    """
    if env_norm is None:
        return None
    y = target_norm - target_norm.mean(1, keepdim=True)
    e = env_norm - env_norm.mean(1, keepdim=True)
    num = (y * e).mean(1)
    den = torch.sqrt((y.pow(2).mean(1) + _EPS) * (e.pow(2).mean(1) + _EPS))
    return (num / den).abs().clamp(0.0, 1.0)


class TargetForecastCore(nn.Module):
    """Target-history target-history-iTransformer core returning normalized prediction and target token."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.output_attention = getattr(configs, 'output_attention', False)
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False, configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def encode(self, y: torch.Tensor, x_mark_enc=None):
        y_norm, mean, std = _norm_last_dim(y)
        enc = self.enc_embedding(y_norm, x_mark_enc)
        enc, attns = self.encoder(enc, attn_mask=None)
        return enc, y_norm, mean, std, attns

    def project_norm(self, enc: torch.Tensor):
        # First token is the target variate. Additional tokens, if any, are time-marker tokens.
        return self.projection(enc).permute(0, 2, 1)[:, :, :1]

    def denorm(self, pred_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        return pred_norm * std[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1) + \
            mean[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

    def forward(self, y: torch.Tensor, x_mark_enc=None, token_delta=None, norm_residual=None):
        enc, y_norm, mean, std, attns = self.encode(y, x_mark_enc)
        if token_delta is not None:
            enc = enc.clone()
            enc[:, :1, :] = enc[:, :1, :] + token_delta
        pred_norm = self.project_norm(enc)
        if norm_residual is not None:
            pred_norm = pred_norm + norm_residual
        pred = self.denorm(pred_norm, mean, std)
        return pred, pred_norm, enc, y_norm, mean, std, attns

