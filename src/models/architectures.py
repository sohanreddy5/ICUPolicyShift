"""Six standardized ICU prediction architectures + Policy-Invariant GRL head.

Fixes key bugs found in the initial scaffold:
  1. ``DeepJointModel`` predicts strictly FUTURE time-until-next-observation
     (t' > t, never leaking current mask_t == 1) using a vectorized GPU/CPU scan.
  2. ``CTTransformerModel`` uses exact elapsed hour timestamps (0..T-1), not
     ``mean_delta.cumsum()``.
  3. ``GRUDModel`` initializes ``x_last`` to the training-fold empirical mean
     ``x_mean`` rather than raw zeros.
  4. ``PolicyInvariantWrapper`` adds a Ganin et al. (2016) Gradient Reversal Layer
     (GRL) predicting per-stay log observation density to suppress observation-policy
     shortcuts inside the shared latent representation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ---------------------------------------------------------------------------
# Gradient Reversal Layer (Ganin et al. 2016)
# ---------------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


# ---------------------------------------------------------------------------
# Vectorized future next-observation-time target (STRICTLY t' > t)
# ---------------------------------------------------------------------------

def compute_future_next_obs_targets(masks: torch.Tensor, lengths: torch.Tensor, max_gap: float = 48.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (targets, valid_mask) where targets[b, t, d] = min{t' > t : m[b, t', d] == 1} - t.

    Strictly causal/future-looking: observation at current step t does NOT set
    target[b, t, d] = 0 (fixing the mask-leakage bug in the legacy DeepJoint code).
    """
    b, t_max, d = masks.shape
    device = masks.device
    targets = torch.zeros((b, t_max, d), dtype=masks.dtype, device=device)
    valid = torch.zeros((b, t_max, d), dtype=masks.dtype, device=device)

    next_gap = torch.full((b, d), float("inf"), dtype=masks.dtype, device=device)
    for t in range(t_max - 1, -1, -1):
        # At timestep t, next_gap currently holds distance to earliest observed t' > t
        has_future = torch.isfinite(next_gap)
        targets[:, t, :] = torch.where(has_future, next_gap.clamp(max=max_gap), torch.zeros_like(next_gap))
        valid[:, t, :] = has_future.to(masks.dtype)
        # Update for t-1: if observed at t, distance from t-1 to t is 1.0; else add 1.0
        obs_t = masks[:, t, :] > 0.5
        next_gap = torch.where(obs_t, torch.ones_like(next_gap), next_gap + 1.0)

    # Zero out padded timesteps beyond stay length
    t_idx = torch.arange(t_max, device=device)[None, :, None]
    in_len = (t_idx < lengths[:, None, None]).to(masks.dtype)
    valid = valid * in_len
    targets = targets * valid
    return targets, valid


# ---------------------------------------------------------------------------
# Tabular XGBoost feature extraction (R1 / R2 / R3 explicitly separable)
# ---------------------------------------------------------------------------

def extract_tabular_features(
    values: np.ndarray,
    masks: np.ndarray,
    deltas: np.ndarray,
    static: np.ndarray,
    lengths: np.ndarray,
    layer_mode: str = "R1+R2+R3",
) -> np.ndarray:
    """Vectorized extraction of nested representation layers (Pike 2026 convention).

    layer_mode:
      - ``R1``: latest observed value per variable (+ static)
      - ``R1+R2``: latest, mean, std, min, max, slope (values only, no masks/counts/deltas)
      - ``R1+R2+R3``: adds observation count, observation fraction, mean delta, final delta
    """
    n, t_max, d = values.shape
    t_idx = np.arange(t_max)[None, :, None]
    valid = (t_idx < lengths[:, None, None])
    obs = valid & (masks > 0.5)
    obs_f = obs.astype(np.float32)

    # Count per stay-variable
    cnt = obs_f.sum(axis=1)  # [N, D]
    has_obs = cnt > 0

    # Latest observed value (vectorized via reversed argmax)
    rev_obs = obs[:, ::-1, :]
    last_pos = t_max - 1 - np.argmax(rev_obs, axis=1)  # [N, D]
    n_grid = np.arange(n)[:, None]
    d_grid = np.arange(d)[None, :]
    latest = np.where(has_obs, values[n_grid, last_pos, d_grid], 0.0).astype(np.float32)

    blocks = [latest]

    if layer_mode in ("R1+R2", "R1+R2+R3"):
        safe_v = np.where(obs, values, 0.0)
        mean_v = np.where(has_obs, safe_v.sum(axis=1) / np.maximum(cnt, 1.0), 0.0)
        var_v = np.where(obs, (values - mean_v[:, None, :]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt, 1.0)
        std_v = np.where(cnt > 1, np.sqrt(np.maximum(var_v, 0.0)), 0.0)

        min_v = np.where(has_obs, np.where(obs, values, np.inf).min(axis=1), 0.0)
        max_v = np.where(has_obs, np.where(obs, values, -np.inf).max(axis=1), 0.0)

        # First observed value for simple trend (latest - first) / span
        first_pos = np.argmax(obs, axis=1)
        first = np.where(has_obs, values[n_grid, first_pos, d_grid], 0.0)
        span = np.maximum((last_pos - first_pos).astype(np.float32), 1.0)
        slope = np.where(cnt > 1, (latest - first) / span, 0.0)

        blocks.extend([mean_v, std_v, min_v, max_v, slope])

    if layer_mode == "R1+R2+R3":
        frac = cnt / np.maximum(lengths[:, None].astype(np.float32), 1.0)
        last_len_idx = np.clip(lengths - 1, 0, t_max - 1)
        final_delta = deltas[n_grid, last_len_idx[:, None], d_grid]
        valid_f = valid.astype(np.float32)
        mean_delta = (deltas * valid_f).sum(axis=1) / np.maximum(lengths[:, None].astype(np.float32), 1.0)
        # Global stay-level observation density summary (3 scalars)
        total_obs_rate = cnt.sum(axis=1, keepdims=True) / np.maximum(lengths[:, None].astype(np.float32) * d, 1.0)
        blocks.extend([cnt, frac, mean_delta, final_delta, total_obs_rate])

    if static is not None and static.shape[1] > 0:
        blocks.append(static.astype(np.float32))

    return np.concatenate(blocks, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# PyTorch Recurrent & Attention Models
# ---------------------------------------------------------------------------

def _build_channel_input(
    values: torch.Tensor,
    masks: torch.Tensor,
    deltas: torch.Tensor,
    layer_mode: str,
) -> torch.Tensor:
    xv = values * masks
    if layer_mode == "R1+R2+R3":
        return torch.cat([xv, masks, torch.log1p(deltas.clamp(min=0.0))], dim=-1)
    if layer_mode == "values+masks":
        return torch.cat([xv, masks], dim=-1)
    if layer_mode == "values_only":
        return xv
    raise ValueError(f"Unknown layer_mode: {layer_mode}")


def _input_mult(layer_mode: str) -> int:
    return {"R1+R2+R3": 3, "values+masks": 2, "values_only": 1}[layer_mode]


class RecurrentClassifier(nn.Module):
    """Unified GRU / LSTM baseline supporting R1/R2/R3 channel ablations and GRL."""

    def __init__(
        self,
        cell_type: str,
        input_dim: int,
        static_dim: int = 0,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        layer_mode: str = "R1+R2+R3",
        use_grl: bool = False,
        grl_lambda: float = 0.3,
    ):
        super().__init__()
        self.cell_type = cell_type
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.hidden_size = hidden_size
        self.layer_mode = layer_mode
        self.use_grl = use_grl
        self.grl_lambda = grl_lambda

        in_dim = input_dim * _input_mult(layer_mode)
        rnn_cls = nn.GRU if cell_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        cls_in = hidden_size + static_dim
        self.head = nn.Sequential(
            nn.Linear(cls_in, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        if use_grl:
            self.density_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1),
            )

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
        static: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x = _build_channel_input(values, masks, deltas, self.layer_mode)
        packed = pack_padded_sequence(
            x, lengths.detach().cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )
        _, h_out = self.rnn(packed)
        if self.cell_type == "lstm":
            h = h_out[0][-1]
        else:
            h = h_out[-1]
        h = self.norm(h)

        feat = torch.cat([h, static], dim=-1) if self.static_dim > 0 else h
        logits = self.head(feat).squeeze(-1)
        out: Dict[str, torch.Tensor] = {"logits": logits, "probs": torch.sigmoid(logits)}

        if self.use_grl:
            # Predict stay-level observation density via gradient reversal
            b, t_max, d = masks.shape
            obs_rate = masks.sum(dim=(1, 2)) / (lengths.float().clamp(min=1.0) * d)
            pred_rate = self.density_head(grad_reverse(h, self.grl_lambda)).squeeze(-1)
            out["aux_loss"] = F.mse_loss(pred_rate, obs_rate)
        return out


class GRUDCell(nn.Module):
    """Che et al. (2018) GRU-D cell with diagonal input decay & trainable hidden decay."""

    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.gamma_x_weight = nn.Parameter(torch.zeros(input_dim))
        self.gamma_x_bias = nn.Parameter(torch.zeros(input_dim))
        self.W_gamma_h = nn.Linear(input_dim, hidden_size)
        gate_in = input_dim * 2 + hidden_size
        self.linear_z = nn.Linear(gate_in, hidden_size)
        self.linear_r = nn.Linear(gate_in, hidden_size)
        self.linear_n = nn.Linear(gate_in, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        d: torch.Tensor,
        h: torch.Tensor,
        x_last: torch.Tensor,
        x_mean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = torch.exp(-F.relu(d * self.gamma_x_weight + self.gamma_x_bias))
        x_hat = m * x + (1.0 - m) * (gx * x_last + (1.0 - gx) * x_mean)
        gh = torch.exp(-F.relu(self.W_gamma_h(d)))
        h_d = gh * h
        inp = torch.cat([x_hat, m, h_d], dim=-1)
        z = torch.sigmoid(self.linear_z(inp))
        r = torch.sigmoid(self.linear_r(inp))
        n = torch.tanh(self.linear_n(torch.cat([x_hat, m, r * h_d], dim=-1)))
        h_new = (1.0 - z) * h_d + z * n
        x_last_new = m * x + (1.0 - m) * x_last
        return h_new, x_last_new


class GRUDClassifier(nn.Module):
    """GRU-D with bug-fixed x_last initialization at training empirical mean."""

    def __init__(
        self,
        input_dim: int,
        static_dim: int = 0,
        hidden_size: int = 64,
        dropout: float = 0.25,
        x_mean: Optional[np.ndarray] = None,
        use_grl: bool = False,
        grl_lambda: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.hidden_size = hidden_size
        self.use_grl = use_grl
        self.grl_lambda = grl_lambda
        mean_t = torch.zeros(input_dim) if x_mean is None else torch.tensor(x_mean, dtype=torch.float32)
        self.register_buffer("x_mean", mean_t)
        self.cell = GRUDCell(input_dim, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        cls_in = hidden_size + static_dim
        self.head = nn.Sequential(
            nn.Linear(cls_in, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        if use_grl:
            self.density_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1),
            )

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
        static: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t_max, d = values.shape
        device = values.device
        h = torch.zeros((b, self.hidden_size), device=device)
        x_last = self.x_mean.unsqueeze(0).expand(b, d).clone()
        hs = []
        for t in range(t_max):
            h, x_last = self.cell(values[:, t, :], masks[:, t, :], deltas[:, t, :], h, x_last, self.x_mean)
            hs.append(h)
        h_all = torch.stack(hs, dim=1)  # [B, T, H]
        idx = (lengths.long() - 1).clamp(min=0, max=t_max - 1)
        h_final = self.norm(h_all[torch.arange(b, device=device), idx])
        feat = torch.cat([h_final, static], dim=-1) if self.static_dim > 0 else h_final
        logits = self.head(feat).squeeze(-1)
        out: Dict[str, torch.Tensor] = {"logits": logits, "probs": torch.sigmoid(logits)}
        if self.use_grl:
            obs_rate = masks.sum(dim=(1, 2)) / (lengths.float().clamp(min=1.0) * d)
            pred_rate = self.density_head(grad_reverse(h_final, self.grl_lambda)).squeeze(-1)
            out["aux_loss"] = F.mse_loss(pred_rate, obs_rate)
        return out


class CTTransformerClassifier(nn.Module):
    """Continuous-time Transformer with true elapsed-hour sinusoidal encoding."""

    def __init__(
        self,
        input_dim: int,
        static_dim: int = 0,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        layer_mode: str = "R1+R2+R3",
        use_grl: bool = False,
        grl_lambda: float = 0.3,
    ):
        super().__init__()
        self.static_dim = static_dim
        self.layer_mode = layer_mode
        self.use_grl = use_grl
        self.grl_lambda = grl_lambda
        in_dim = input_dim * _input_mult(layer_mode)
        self.proj = nn.Linear(in_dim, d_model)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(1000.0) / d_model))
        self.register_buffer("div_term", div)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        cls_in = d_model + static_dim
        self.head = nn.Sequential(
            nn.Linear(cls_in, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        if use_grl:
            self.density_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1),
            )

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
        static: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t_max, d = values.shape
        device = values.device
        x = _build_channel_input(values, masks, deltas, self.layer_mode)
        x = self.proj(x)
        # True elapsed hours 0, 1, ..., T-1 (fixes cumsum(mean_delta) bug)
        t_pos = torch.arange(t_max, dtype=torch.float32, device=device)[None, :, None]
        ang = t_pos * self.div_term[None, None, :]
        pe = torch.zeros((1, t_max, x.size(-1)), device=device)
        pe[:, :, 0::2] = torch.sin(ang)
        pe[:, :, 1::2] = torch.cos(ang)
        x = x + pe

        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        seq_range = torch.arange(t_max, device=device)[None, :]
        pad_mask = seq_range >= lengths[:, None]
        pad_mask = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=device), pad_mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        h = self.norm(x[:, 0, :])
        feat = torch.cat([h, static], dim=-1) if self.static_dim > 0 else h
        logits = self.head(feat).squeeze(-1)
        out: Dict[str, torch.Tensor] = {"logits": logits, "probs": torch.sigmoid(logits)}
        if self.use_grl:
            obs_rate = masks.sum(dim=(1, 2)) / (lengths.float().clamp(min=1.0) * d)
            pred_rate = self.density_head(grad_reverse(h, self.grl_lambda)).squeeze(-1)
            out["aux_loss"] = F.mse_loss(pred_rate, obs_rate)
        return out


class DeepJointClassifier(nn.Module):
    """Joint observation-process + outcome network (strictly future next-obs target)."""

    def __init__(
        self,
        input_dim: int,
        static_dim: int = 0,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        obs_loss_weight: float = 0.15,
        use_grl: bool = False,
        grl_lambda: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.obs_loss_weight = obs_loss_weight
        self.use_grl = use_grl
        self.grl_lambda = grl_lambda
        self.encoder = nn.GRU(
            input_size=input_dim * 3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.obs_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, input_dim),
            nn.Softplus(),
        )
        cls_in = hidden_size + static_dim
        self.head = nn.Sequential(
            nn.Linear(cls_in, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        if use_grl:
            self.density_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1),
            )

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
        static: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t_max, d = values.shape
        x = torch.cat([values * masks, masks, torch.log1p(deltas.clamp(min=0.0))], dim=-1)
        packed = pack_padded_sequence(
            x, lengths.detach().cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )
        p_out, h_n = self.encoder(packed)
        enc_out, _ = pad_packed_sequence(p_out, batch_first=True, total_length=t_max)
        h = self.norm(h_n[-1])

        obs_pred = self.obs_head(enc_out)
        obs_tgt, obs_valid = compute_future_next_obs_targets(masks, lengths, max_gap=48.0)
        denom = obs_valid.sum().clamp(min=1.0)
        obs_loss = (F.huber_loss(obs_pred, obs_tgt, reduction="none", delta=2.0) * obs_valid).sum() / denom
        aux = self.obs_loss_weight * obs_loss

        if self.use_grl:
            obs_rate = masks.sum(dim=(1, 2)) / (lengths.float().clamp(min=1.0) * d)
            pred_rate = self.density_head(grad_reverse(h, self.grl_lambda)).squeeze(-1)
            aux = aux + F.mse_loss(pred_rate, obs_rate)

        feat = torch.cat([h, static], dim=-1) if self.static_dim > 0 else h
        logits = self.head(feat).squeeze(-1)
        return {"logits": logits, "probs": torch.sigmoid(logits), "aux_loss": aux}


def build_torch_model(
    model_name: str,
    input_dim: int,
    static_dim: int,
    layer_mode: str = "R1+R2+R3",
    mitigation: str = "standard",
    hidden_size: int = 64,
    x_mean: Optional[np.ndarray] = None,
) -> nn.Module:
    use_grl = mitigation == "policy_invariant"
    if model_name == "gru":
        return RecurrentClassifier("gru", input_dim, static_dim, hidden_size=hidden_size, layer_mode=layer_mode, use_grl=use_grl)
    if model_name == "lstm":
        return RecurrentClassifier("lstm", input_dim, static_dim, hidden_size=hidden_size, layer_mode=layer_mode, use_grl=use_grl)
    if model_name == "gru_d":
        return GRUDClassifier(input_dim, static_dim, hidden_size=hidden_size, x_mean=x_mean, use_grl=use_grl)
    if model_name == "transformer":
        return CTTransformerClassifier(input_dim, static_dim, d_model=hidden_size, layer_mode=layer_mode, use_grl=use_grl)
    if model_name == "deep_joint":
        return DeepJointClassifier(input_dim, static_dim, hidden_size=hidden_size, use_grl=use_grl)
    raise ValueError(f"Unknown PyTorch model: {model_name}")
