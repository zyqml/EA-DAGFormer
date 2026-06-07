# -*- coding: utf-8 -*-
"""
EA-DAGFormer module blocks.

These blocks are designed for the current tunnel displacement project:
- target is one cumulative displacement axis, placed as the last channel;
- env channels are temp/rain/rh before the target;
- EA-DAGFormer training means one axis-shared model trained on pooled points.

The modules keep the EA-DAGFormer-iTransformer target-history backbone, but add a real
secondary branch:
- FullDAGBranch: temporal-causality + channel-causality exogenous branch.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-5


def _zero_init(module: nn.Module):
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.zeros_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


class CompressAndProject(nn.Module):
    """DAG-style compression of [B, L, D] into [B, d_model]."""

    def __init__(self, dim: int, seq_len: int, d_model: int):
        super().__init__()
        self.linear_to_m = nn.Linear(dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len * 2),
            nn.GELU(),
            nn.Linear(seq_len * 2, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        x = self.linear_to_m(x).squeeze(-1)  # [B,L]
        return self.mlp(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1)]


class PatchEmbedding(nn.Module):
    """DAG patch embedding: [B, N, L] -> [B*N, P, D]."""

    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int, dropout: float):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        # x: [B, N, L]
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patch_num = x.shape[2]
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars, patch_num


class ExogInjectAttentionLayer(nn.Module):
    """Transformer encoder layer with optional DAG-style exogenous attention injection."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, activation: str = 'gelu', output_attention: bool = False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f'd_model={d_model} must be divisible by n_heads={n_heads}')
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.output_attention = output_attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation != 'relu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # [B,H,L,Dh]

    def forward(self, x: torch.Tensor, exog_attn: Optional[torch.Tensor] = None, attn_alpha: Optional[torch.Tensor] = None):
        B, L, _ = x.shape
        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B,H,L,L]
        attn = torch.softmax(scores, dim=-1)
        if exog_attn is not None:
            # exog_attn expected [B,H,L,L] or broadcastable. If patch counts differ,
            # interpolate the exogenous attention map to current patch resolution.
            if exog_attn.shape[-1] != L or exog_attn.shape[-2] != L:
                exog_attn = F.interpolate(
                    exog_attn.reshape(B * self.n_heads, 1, exog_attn.shape[-2], exog_attn.shape[-1]),
                    size=(L, L), mode='bilinear', align_corners=False
                ).reshape(B, self.n_heads, L, L)
            if attn_alpha is None:
                attn_alpha = 0.5
            if torch.is_tensor(attn_alpha):
                while attn_alpha.dim() < attn.dim():
                    attn_alpha = attn_alpha.unsqueeze(-1)
            attn = torch.softmax(torch.log(attn.clamp_min(1e-8)) + attn_alpha * exog_attn, dim=-1)
        attn_drop = self.dropout(attn)
        out = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(B, L, self.d_model)
        x = self.norm1(x + self.dropout(self.o_proj(out)))
        x = self.norm2(x + self.ffn(x))
        return x, attn if self.output_attention else None


class ExogInjectEncoder(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, e_layers: int, dropout: float, activation: str = 'gelu', output_attention: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([
            ExogInjectAttentionLayer(d_model, n_heads, d_ff, dropout, activation=activation, output_attention=output_attention)
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, exog_attns: Optional[List[torch.Tensor]] = None, attn_alpha: Optional[torch.Tensor] = None):
        exog_attns = exog_attns or [None] * len(self.layers)
        attns = []
        for layer, ea in zip(self.layers, exog_attns):
            x, attn = layer(x, exog_attn=ea, attn_alpha=attn_alpha)
            attns.append(attn)
        return self.norm(x), attns


class FlattenHead(nn.Module):
    def __init__(self, n_vars: int, nf: int, target_window: int, dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,N,D,P] -> [B,N,target_window]
        return self.dropout(self.linear(self.flatten(x)))


class DAGTemporalCausalityBranch(nn.Module):
    """Closer adaptation of DAG TemporalCausalityEncoder for one target + env history."""

    def __init__(self, seq_len: int, pred_len: int, env_dim: int, patch_len: int, stride: int,
                 d_model: int, d_ff: int, n_heads: int, e_layers: int, dropout: float, activation: str):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.env_dim = env_dim
        padding = stride
        self.exog_patch_embedding = PatchEmbedding(d_model, patch_len, stride, padding, dropout)
        self.x_patch_embedding = PatchEmbedding(d_model, patch_len, stride, padding, dropout)
        self.encoder_exog = ExogInjectEncoder(d_model, d_ff, n_heads, e_layers, dropout, activation, output_attention=True)
        self.encoder_x = ExogInjectEncoder(d_model, d_ff, n_heads, e_layers, dropout, activation, output_attention=False)
        self.x_projector = CompressAndProject(1, seq_len, d_model)
        self.exog_projector = CompressAndProject(env_dim, seq_len, d_model)
        patch_num = int((seq_len - patch_len) / stride + 2)
        self.head_nf = d_model * patch_num
        self.exog_head = FlattenHead(env_dim, self.head_nf, pred_len, dropout)
        self.x_head = FlattenHead(1, self.head_nf, pred_len, dropout)

    def forward(self, y_norm: torch.Tensor, env_norm: torch.Tensor, future_env_norm: Optional[torch.Tensor] = None):
        B = y_norm.size(0)
        patch_exog, exog_vars, _ = self.exog_patch_embedding(env_norm.transpose(1, 2))
        patch_y, y_vars, _ = self.x_patch_embedding(y_norm.transpose(1, 2))

        enc_exog, exog_attns = self.encoder_exog(patch_exog)
        # Average exogenous attention across env variables to inject into target patch attention.
        agg_attns = []
        for a in exog_attns:
            if a is None:
                agg_attns.append(None)
            else:
                # [B*E,H,P,P] -> [B,H,P,P]
                agg_attns.append(a.reshape(B, exog_vars, a.shape[1], a.shape[2], a.shape[3]).mean(dim=1))

        x_proj = self.x_projector(y_norm)
        ex_proj = self.exog_projector(env_norm)
        attn_alpha = torch.sigmoid(torch.einsum('bd,bd->b', x_proj, ex_proj)).view(B, 1, 1, 1)
        enc_y, _ = self.encoder_x(patch_y, exog_attns=agg_attns, attn_alpha=attn_alpha)

        enc_exog = enc_exog.reshape(B, exog_vars, enc_exog.shape[-2], enc_exog.shape[-1]).permute(0, 1, 3, 2)
        enc_y = enc_y.reshape(B, y_vars, enc_y.shape[-2], enc_y.shape[-1]).permute(0, 1, 3, 2)
        env_pred = self.exog_head(enc_exog).permute(0, 2, 1)  # [B,pred,E]
        y_pred = self.x_head(enc_y).permute(0, 2, 1)          # [B,pred,1]

        loss = None
        if future_env_norm is not None and future_env_norm.shape[-1] == self.env_dim:
            loss = F.mse_loss(env_pred, future_env_norm)
        return y_pred, env_pred, loss


class VarDataEmbedding(nn.Module):
    """DAG channel embedding: variable tokens with global context."""

    def __init__(self, seq_len: int, var_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.global_embedding = CompressAndProject(var_dim, seq_len, max(1, d_model // 4))
        self.projector = nn.Linear(d_model + max(1, d_model // 4), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,L,E] -> [B,E,D]
        B, L, E = x.shape
        global_emb = self.global_embedding(x).unsqueeze(1).expand(-1, E, -1)
        val = self.value_embedding(x.permute(0, 2, 1))
        return self.dropout(self.projector(torch.cat([val, global_emb], dim=-1)))


class DAGChannelCausalityBranch(nn.Module):
    """Closer adaptation of DAG CovCausalityEncoder for env-history/future relation."""

    def __init__(self, seq_len: int, pred_len: int, env_dim: int, d_model: int, d_ff: int,
                 n_heads: int, e_layers: int, dropout: float, activation: str):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.env_dim = env_dim
        self.history_enc_embedding = VarDataEmbedding(seq_len, env_dim, d_model, dropout)
        self.future_enc_embedding = VarDataEmbedding(pred_len, env_dim, d_model, dropout)
        self.history_encoder = ExogInjectEncoder(d_model, d_ff, n_heads, e_layers, dropout, activation, output_attention=True)
        self.future_encoder = ExogInjectEncoder(d_model, d_ff, n_heads, e_layers, dropout, activation, output_attention=False)
        self.history_exog_projector = CompressAndProject(env_dim, seq_len, d_model)
        self.future_exog_projector = CompressAndProject(env_dim, pred_len, d_model)
        self.future_to_pred = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, pred_len))
        self.history_to_backcast = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, seq_len))
        self.route = nn.Sequential(
            nn.Linear(env_dim + 4, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, env_dim)
        )

    @staticmethod
    def _corr(y: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        yy = y - y.mean(1, keepdim=True)
        ee = env - env.mean(1, keepdim=True)
        num = (yy * ee).mean(1)
        den = torch.sqrt((yy.pow(2).mean(1) + _EPS) * (ee.pow(2).mean(1) + _EPS))
        return (num / den).abs().clamp(0.0, 1.0)

    def forward(self, y_norm: torch.Tensor, env_hist_norm: torch.Tensor, env_future_norm: torch.Tensor):
        B = y_norm.size(0)
        hist_tokens = self.history_enc_embedding(env_hist_norm)
        fut_tokens = self.future_enc_embedding(env_future_norm)
        hist_enc, hist_attns = self.history_encoder(hist_tokens)

        hist_proj = self.history_exog_projector(env_hist_norm)
        fut_proj = self.future_exog_projector(env_future_norm)
        attn_alpha = torch.sigmoid(torch.einsum('bd,bd->b', hist_proj, fut_proj)).view(B, 1, 1, 1)
        fut_enc, _ = self.future_encoder(fut_tokens, exog_attns=hist_attns, attn_alpha=attn_alpha)

        dy = y_norm[:, 1:, 0] - y_norm[:, :-1, 0]
        corr = self._corr(y_norm, env_hist_norm)
        stats = torch.stack([
            y_norm[:, -1, 0], y_norm[:, :, 0].mean(-1), y_norm[:, :, 0].std(-1, unbiased=False), dy.mean(-1)
        ], dim=-1)
        weights = torch.softmax(self.route(torch.cat([corr, stats], dim=-1)) + corr, dim=-1)  # [B,E]

        fut_ctx = torch.sum(fut_enc * weights.unsqueeze(-1), dim=1)  # [B,D]
        hist_ctx = torch.sum(hist_enc * weights.unsqueeze(-1), dim=1)
        y_pred = self.future_to_pred(fut_ctx).unsqueeze(-1)          # [B,pred,1]
        y_back = self.history_to_backcast(hist_ctx).unsqueeze(-1)    # [B,seq,1]
        back_loss = F.mse_loss(y_back, y_norm)
        return y_pred, back_loss


class FullDAGBranch(nn.Module):
    """DAG temporal + channel causality branch in normalized target space."""

    def __init__(self, seq_len: int, pred_len: int, env_dim: int, patch_len: int, stride: int,
                 d_model: int, d_ff: int, n_heads: int, e_layers: int, dropout: float,
                 activation: str = 'gelu', alpha: float = 0.5, use_future_exog: bool = False):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.env_dim = env_dim
        self.alpha = float(alpha)
        self.use_future_exog = bool(use_future_exog)
        self.temporal = DAGTemporalCausalityBranch(seq_len, pred_len, env_dim, patch_len, stride,
                                                   d_model, d_ff, n_heads, e_layers, dropout, activation)
        self.channel = DAGChannelCausalityBranch(seq_len, pred_len, env_dim, d_model, d_ff,
                                                 n_heads, e_layers, dropout, activation)
        self.last_temporal_pred = None
        self.last_channel_pred = None
        self.last_env_future_source = None

    def forward(self, y_norm: torch.Tensor, env_norm: torch.Tensor, future_env_norm: Optional[torch.Tensor] = None):
        t_pred, env_pred, temp_loss = self.temporal(y_norm, env_norm, future_env_norm)
        if self.use_future_exog and future_env_norm is not None:
            env_for_channel = future_env_norm
            self.last_env_future_source = 'true_future_env'
        else:
            env_for_channel = env_pred.detach() if not self.training else env_pred
            self.last_env_future_source = 'predicted_future_env_from_history'
        c_pred, cov_loss = self.channel(y_norm, env_norm, env_for_channel)
        out = self.alpha * t_pred + (1.0 - self.alpha) * c_pred
        self.last_temporal_pred = t_pred.detach()
        self.last_channel_pred = c_pred.detach()
        aux_terms = []
        if temp_loss is not None:
            aux_terms.append(temp_loss)
        if cov_loss is not None:
            aux_terms.append(cov_loss)
        aux = None
        if aux_terms:
            aux = aux_terms[0]
            for t in aux_terms[1:]:
                aux = aux + t
        return out, aux

