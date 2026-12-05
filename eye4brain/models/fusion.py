"""Classical cross-attention, shared-private fusion, and residual/statistical branches."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .eye_encoder import EYE_GROUP_NAMES


class CompactCrossAttention(nn.Module):
    """Bidirectional multi-head classical cross-attention with safe missing-modality masks."""

    def __init__(self, d_model: int = 24, heads: int = 4, dropout: float = 0.5) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model must be divisible by heads.")
        self.eeg_to_eye = nn.MultiheadAttention(d_model, heads, dropout=dropout, bias=False, batch_first=True)
        self.eye_to_eeg = nn.MultiheadAttention(d_model, heads, dropout=dropout, bias=False, batch_first=True)
        self.eeg_norm = nn.LayerNorm(d_model)
        self.eye_norm = nn.LayerNorm(d_model)
        self.eeg_scale = nn.Parameter(torch.tensor(0.1))
        self.eye_scale = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _safe_mask(mask: Tensor) -> Tensor:
        valid = mask.bool().clone()
        missing = ~valid.any(dim=-1)
        valid[:, 0] = valid[:, 0] | missing
        return valid

    def forward(
        self,
        eeg: Tensor,
        eye: Tensor,
        eye_valid: Tensor | None,
        eeg_valid: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if eye_valid is None:
            eye_valid = torch.ones(eye.shape[:2], device=eye.device, dtype=torch.bool)
        if eeg_valid is None:
            eeg_valid = torch.ones(eeg.shape[:2], device=eeg.device, dtype=torch.bool)
        eye_valid = eye_valid.bool()
        eeg_valid = eeg_valid.bool()

        safe_eye = self._safe_mask(eye_valid)
        safe_eeg = self._safe_mask(eeg_valid)
        eye_values = eye * eye_valid.unsqueeze(-1).to(eye.dtype)
        eeg_values = eeg * eeg_valid.unsqueeze(-1).to(eeg.dtype)

        eeg_ctx = self.eeg_to_eye(
            eeg, eye_values, eye_values, key_padding_mask=~safe_eye, need_weights=False
        )[0]
        eye_ctx = self.eye_to_eeg(
            eye_values, eeg_values, eeg_values, key_padding_mask=~safe_eeg, need_weights=False
        )[0]
        aligned_eeg = self.eeg_norm(eeg + self.eeg_scale * eeg_ctx)
        aligned_eye = self.eye_norm(eye_values + self.eye_scale * eye_ctx)
        aligned_eye = aligned_eye * eye_valid.unsqueeze(-1).to(aligned_eye.dtype)
        return aligned_eeg, aligned_eye


class SharedPrivateDecomposition(nn.Module):
    """Decompose modality embeddings into shared (c_e, c_o) and modality-private (p_e, p_o) codes."""

    def __init__(self, dim: int = 24) -> None:
        super().__init__()
        self.c_e = nn.Linear(dim, dim, bias=False)
        self.p_e = nn.Linear(dim, dim, bias=False)
        self.c_o = nn.Linear(dim, dim, bias=False)
        self.p_o = nn.Linear(dim, dim, bias=False)

    def forward(self, e: Tensor, o: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            torch.tanh(self.c_e(e)),
            torch.tanh(self.p_e(e)),
            torch.tanh(self.c_o(o)),
            torch.tanh(self.p_o(o)),
        )


class SeparateRawFeatureFusion(nn.Module):
    """Reliability-gated fusion of temporally averaged raw EEG DE and eye-movement features."""

    def __init__(self, eeg_dim: int, eye_dim: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.eeg_encoder = nn.Sequential(
            nn.LayerNorm(eeg_dim),
            nn.Linear(eeg_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        self.eye_encoder = nn.Sequential(
            nn.LayerNorm(eye_dim),
            nn.Linear(eye_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.gate = nn.Sequential(nn.Linear(129, 64), nn.GELU(), nn.Linear(64, 2))
        self.fusion = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
        )

    def forward(self, eeg: Tensor, eye: Tensor, eye_valid_ratio: Tensor) -> Tensor:
        eeg_h = self.eeg_encoder(eeg.clamp(-8.0, 8.0))
        eye_h = self.eye_encoder(eye.clamp(-8.0, 8.0))
        weights = self.gate(torch.cat((eeg_h, eye_h, eye_valid_ratio[:, None]), dim=-1)).softmax(dim=-1)
        fused = torch.cat((weights[:, 0:1] * eeg_h, weights[:, 1:2] * eye_h), dim=-1)
        return self.fusion(fused)


class ChannelResidual(nn.Module):
    """62-channel multi-scale temporal convolution and spatial-graph EEG residual bypass."""

    def __init__(
        self,
        regions: Sequence[Sequence[int]],
        width: int = 16,
        scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        adjacency = torch.eye(62)
        for region in regions:
            for i in region:
                adjacency[i, list(region)] = 1.0
        self.register_buffer("adjacency", adjacency / adjacency.sum(dim=-1, keepdim=True))

        self.band = nn.Linear(5, width)
        self.electrode = nn.Parameter(torch.zeros(1, 1, 62, width))
        self.temporal = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=k, padding=k // 2, groups=width) for k in (3, 5, 7)]
        )
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 1)
        self.out = nn.Linear(width, 16)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x: Tensor, window_mask: Tensor | None = None) -> Tensor:
        b, t, c, _ = x.shape
        h = self.band(x.clamp(-8.0, 8.0)) + self.electrode
        valid = None
        if window_mask is not None:
            valid = window_mask.bool()
            h = h * valid[:, :, None, None]

        temporal = h.permute(0, 2, 3, 1).reshape(b * c, -1, t)
        temporal = sum(conv(temporal) for conv in self.temporal) / len(self.temporal)
        h = h + temporal.reshape(b, c, -1, t).permute(0, 3, 1, 2)

        if valid is None:
            pooled = h.mean(dim=1)
        else:
            h = h * valid[:, :, None, None]
            pooled = h.sum(dim=1) / valid.sum(dim=1).clamp_min(1)[:, None, None]

        dynamic = (self.q(pooled) @ self.k(pooled).transpose(-1, -2) / math.sqrt(h.shape[-1])).softmax(dim=-1)
        adjacency = 0.8 * self.adjacency + 0.2 * dynamic
        h = self.norm(h + torch.einsum("bij,btjd->btid", adjacency, h))
        if valid is not None:
            h = h * valid[:, :, None, None]

        h = F.gelu(h).flatten(1, 2)
        score = self.attention(h).squeeze(-1)
        if valid is not None:
            score = score.masked_fill(
                ~valid[:, :, None].expand(-1, -1, c).flatten(1), torch.finfo(score.dtype).min
            )
        alpha = score.softmax(dim=1).unsqueeze(-1)
        return self.scale * self.out((h * alpha).sum(dim=1))


def temporal_statistics(value: Tensor, mask: Tensor | None = None) -> Tensor:
    """Compute concatenated masked temporal mean and standard deviation along dim=1."""
    if mask is None:
        mask = torch.ones(value.shape[:2], device=value.device, dtype=torch.bool)
    valid = mask.bool()
    while valid.ndim < value.ndim:
        valid = valid.unsqueeze(-1)
    clean = value.masked_fill(~valid, 0.0)
    count = valid.sum(dim=1).clamp_min(1)
    mean = clean.sum(dim=1) / count
    centered = (clean - mean.unsqueeze(1)).masked_fill(~valid, 0.0)
    std = (centered.square().sum(dim=1) / count).clamp_min(1e-8).sqrt()
    std = std.masked_fill(count <= 1, 0.0)
    return torch.cat((mean.flatten(1), std.flatten(1)), dim=-1)


class StatisticalFusion(nn.Module):
    """Separate EEG/Eye temporal mean & standard deviation statistical logit branch."""

    def __init__(
        self,
        eye_dims: Mapping[str, int],
        num_classes: int,
        hidden: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.eeg = nn.Sequential(nn.Linear(620, hidden), nn.GELU(), nn.Dropout(dropout))
        self.eye = nn.Sequential(
            nn.Linear(2 * sum(eye_dims.values()), hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = nn.Linear(2 * hidden, num_classes)

    def encode(self, batch: Mapping[str, Tensor]) -> Tensor:
        window_mask = batch.get("window_mask")
        eeg = temporal_statistics(batch["eeg_de"], window_mask)
        mask = batch.get("eye_mask")
        if window_mask is not None:
            window_eye = window_mask[:, :, None].bool()
            mask = window_eye.expand(-1, -1, len(EYE_GROUP_NAMES)) if mask is None else mask.bool() & window_eye
        eye = torch.cat(
            [
                temporal_statistics(batch["eye"][name], mask[:, :, i] if mask is not None else None)
                for i, name in enumerate(EYE_GROUP_NAMES)
            ],
            dim=-1,
        )
        return torch.cat((self.eeg(eeg.clamp(-8.0, 8.0)), self.eye(eye.clamp(-8.0, 8.0))), dim=-1)

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        return self.head(self.encode(batch))
