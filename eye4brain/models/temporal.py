"""Temporal alignment and mixing modules for EEG and eye-movement token sequences."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _shift_time(value: Tensor, offset: int) -> Tensor:
    """Shift sequence tensor along the time axis (dim=1) by `offset`, zero-padding boundaries."""
    if offset == 0:
        return value
    pad_shape = list(value.shape)
    pad_shape[1] = abs(offset)
    padding = value.new_zeros(pad_shape)
    if offset < 0:
        return torch.cat((padding, value[:, :offset]), dim=1)
    return torch.cat((value[:, offset:], padding), dim=1)


class LagAwareCrossAttention(nn.Module):
    """Bidirectional lag-aware cross-modal attention over local offsets (-1, 0, +1).

    Aligns asynchronous neural (EEG) and ocular responses across neighboring 4-second windows
    with learned per-head lag biases and strict missing-window/missing-group masking.
    """

    def __init__(
        self,
        input_dim: int = 24,
        hidden_dim: int = 48,
        heads: int = 4,
        offsets: tuple[int, ...] = (-1, 0, 1),
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads.")
        self.offsets = tuple(offsets)
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.e_in = nn.LayerNorm(input_dim)
        self.o_in = nn.LayerNorm(input_dim)
        self.e_proj = nn.Linear(input_dim, hidden_dim)
        self.o_proj = nn.Linear(input_dim, hidden_dim)

        self.eq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ok = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ov = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.oq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ek = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ev = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.e_out = nn.Linear(hidden_dim, input_dim, bias=False)
        self.o_out = nn.Linear(hidden_dim, input_dim, bias=False)

        self.e_lag_bias = nn.Parameter(torch.zeros(heads, len(self.offsets)))
        self.o_lag_bias = nn.Parameter(torch.zeros(heads, len(self.offsets)))
        self.e_scale = nn.Parameter(torch.tensor(0.1))
        self.o_scale = nn.Parameter(torch.tensor(0.1))
        self.e_norm = nn.LayerNorm(input_dim)
        self.o_norm = nn.LayerNorm(input_dim)

    @staticmethod
    def _attend(scores: Tensor, values: Tensor, valid: Tensor) -> Tensor:
        # scores: [B, T, Q, H, L, G], values: [B, T, L, G, H, D]
        b, t, q, h, l, g = scores.shape
        mask = valid[:, :, None, None, :, :]
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = weights.flatten(-2).softmax(dim=-1).reshape(b, t, q, h, l, g)
        weights = weights * mask
        weights = weights / weights.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
        return torch.einsum("btqhlg,btlghd->btqhd", weights, values)

    def forward(
        self,
        eeg: Tensor,
        eye: Tensor,
        eye_mask: Tensor | None = None,
        window_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, t, n_regions, _ = eeg.shape
        n_groups = eye.shape[2]

        e = self.e_proj(self.e_in(eeg)).reshape(b, t, n_regions, self.heads, self.head_dim)
        o = self.o_proj(self.o_in(eye)).reshape(b, t, n_groups, self.heads, self.head_dim)

        # EEG queries attending to lag-shifted Eye keys/values
        q_e = self.eq(e.reshape(b, t, n_regions, -1)).reshape_as(e)
        k_o = self.ok(o.reshape(b, t, n_groups, -1)).reshape_as(o)
        v_o = self.ov(o.reshape(b, t, n_groups, -1)).reshape_as(o)
        shifted_k_o = torch.stack([_shift_time(k_o, d) for d in self.offsets], dim=2)
        shifted_v_o = torch.stack([_shift_time(v_o, d) for d in self.offsets], dim=2)

        shifted_eye_mask = []
        for d in self.offsets:
            current = (
                torch.ones((b, t, n_groups), device=eeg.device, dtype=torch.bool)
                if eye_mask is None
                else _shift_time(eye_mask.bool(), d)
            )
            time_valid = _shift_time(torch.ones((1, t, 1), device=eeg.device, dtype=torch.bool), d)
            if window_mask is not None:
                time_valid = time_valid & _shift_time(window_mask[:, :, None].bool(), d)
            shifted_eye_mask.append(current & time_valid)
        valid_eye = torch.stack(shifted_eye_mask, dim=2)

        scores_e = torch.einsum("btnhd,btlmhd->btnhlm", q_e, shifted_k_o) / math.sqrt(self.head_dim)
        scores_e = scores_e + self.e_lag_bias[None, None, None, :, :, None]
        context_e = self.e_out(self._attend(scores_e, shifted_v_o, valid_eye).reshape(b, t, n_regions, -1))

        # Eye queries attending to lag-shifted EEG keys/values
        q_o = self.oq(o.reshape(b, t, n_groups, -1)).reshape_as(o)
        k_e = self.ek(e.reshape(b, t, n_regions, -1)).reshape_as(e)
        v_e = self.ev(e.reshape(b, t, n_regions, -1)).reshape_as(e)
        shifted_k_e = torch.stack([_shift_time(k_e, d) for d in self.offsets], dim=2)
        shifted_v_e = torch.stack([_shift_time(v_e, d) for d in self.offsets], dim=2)

        shifted_win_valid = []
        for d in self.offsets:
            valid = _shift_time(torch.ones((1, t), device=eeg.device, dtype=torch.bool), d)
            if window_mask is not None:
                valid = valid & _shift_time(window_mask.bool(), d)
            shifted_win_valid.append(valid)
        time_valid_e = torch.stack(shifted_win_valid, dim=2)[:, :, :, None].expand(
            b, t, len(self.offsets), n_regions
        )

        scores_o = torch.einsum("btmhd,btlrhd->btmhlr", q_o, shifted_k_e) / math.sqrt(self.head_dim)
        scores_o = scores_o + self.o_lag_bias[None, None, None, :, :, None]
        context_o = self.o_out(self._attend(scores_o, shifted_v_e, time_valid_e).reshape(b, t, n_groups, -1))

        aligned_eeg = self.e_norm(eeg + self.e_scale * context_e)
        aligned_eye = self.o_norm(eye + self.o_scale * context_o)
        if window_mask is not None:
            w = window_mask[:, :, None, None].to(aligned_eeg.dtype)
            aligned_eeg = aligned_eeg * w
            aligned_eye = aligned_eye * w
        if eye_mask is not None:
            aligned_eye = aligned_eye * eye_mask.unsqueeze(-1).to(aligned_eye.dtype)
        return aligned_eeg, aligned_eye


class TinyTemporalMixer(nn.Module):
    """Shared depthwise-pointwise temporal convolution with masked attention pooling."""

    def __init__(self, d_model: int = 24) -> None:
        super().__init__()
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.pw = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if mask is not None:
            if mask.shape != x.shape[:3]:
                raise ValueError(f"Temporal mask must be [B, N, T], got {tuple(mask.shape)}.")
            mask = mask.bool()
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        b, n, t, d = x.shape
        y = x.permute(0, 1, 3, 2).reshape(b * n, d, t)
        y = self.pw(F.gelu(self.dw(y))) + y
        y = self.norm(y.reshape(b, n, d, t).permute(0, 1, 3, 2))

        score = self.pool_score(y).squeeze(-1)
        if mask is not None:
            score = score.masked_fill(~mask, torch.finfo(score.dtype).min)
        alpha = torch.softmax(score, dim=-1)
        if mask is not None:
            alpha = alpha * mask
            alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (y * alpha.unsqueeze(-1)).sum(dim=2), alpha


class MaskedMeanTemporalPool(nn.Module):
    """Parameter-free masked temporal average pooling (used in P04 ablation)."""

    def forward(self, x: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        valid = (
            torch.ones(x.shape[:3], device=x.device, dtype=x.dtype)
            if mask is None
            else mask.to(x.dtype)
        )
        weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return (x * weights.unsqueeze(-1)).sum(dim=2), weights
