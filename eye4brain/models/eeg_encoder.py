"""EEG spatial-spectral and multi-view encoders for 62-channel SEED datasets."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn

# Official 62-channel SEED / SEED-IV / SEED-V anatomical grouping (8 brain regions)
DEFAULT_REGIONS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),                         # Prefrontal / Frontal
    (14, 15, 16, 17, 18, 19, 20, 21, 22),                                   # Fronto-Central
    (24, 25, 26, 27, 28, 29, 30),                                           # Central
    (23, 32),                                                               # Left Temporal
    (31, 40),                                                               # Right Temporal
    (33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 48, 49),       # Centro-Parietal / Parietal
    (50, 51, 52, 53, 54, 55, 56),                                           # Parieto-Occipital
    (57, 58, 59, 60, 61),                                                   # Occipital
)


class FixedRegionPool(nn.Module):
    """Mean-pool 62 electrodes into 8 anatomical brain regions (used in P01 ablation)."""

    def __init__(self, region_indices: Sequence[Sequence[int]] = DEFAULT_REGIONS) -> None:
        super().__init__()
        if len(region_indices) != 8 or any(not r for r in region_indices):
            raise ValueError("Exactly eight non-empty electrode regions are required.")
        self.region_indices = tuple(tuple(r) for r in region_indices)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[2] != 62:
            raise ValueError(f"Expected EEG DE tensor [B, T, 62, D], got {tuple(x.shape)}.")
        return torch.stack([x[:, :, ids, :].mean(dim=2) for ids in self.region_indices], dim=2)


class DEViewEncoder(nn.Module):
    """Compact linear projection for region-pooled differential entropy (used in P01 ablation)."""

    def __init__(self, d_model: int = 24) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(5)
        self.proj = nn.Linear(5, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self.proj(self.norm(x)))


class SpatialGraphEncoder(nn.Module):
    """62-electrode spatial-spectral graph encoder with anatomical prior and regional pooling.

    Combines a fixed anatomical region-membership adjacency prior with per-window
    learned dynamic attention edges before attention-pooling electrodes into 8 region tokens.
    """

    def __init__(
        self,
        regions: Sequence[Sequence[int]] = DEFAULT_REGIONS,
        width: int = 32,
        output_dim: int = 24,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        channels = 62
        membership = torch.zeros(len(regions), channels, dtype=torch.bool)
        prior = torch.eye(channels)
        for region_idx, electrode_ids in enumerate(regions):
            membership[region_idx, list(electrode_ids)] = True
            idx = torch.as_tensor(electrode_ids, dtype=torch.long)
            prior[idx[:, None], idx[None, :]] = 1.0
        if not membership.any(0).all() or not membership.any(1).all():
            raise ValueError("EEG regions must cover every electrode and be non-empty.")

        self.register_buffer("membership", membership)
        self.register_buffer("region_prior", prior / prior.sum(dim=-1, keepdim=True))

        self.band_projection = nn.Linear(5, width)
        self.electrode_embedding = nn.Parameter(torch.zeros(1, 1, channels, width))
        self.input_norm = nn.LayerNorm(width)

        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.message = nn.Linear(width, width, bias=False)
        self.graph_norm = nn.LayerNorm(width)

        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(width)

        self.pool_query = nn.Parameter(0.02 * torch.randn(1, 1, len(regions), width))
        self.output_projection = nn.Linear(width, output_dim, bias=False)
        self.output_layer_norm = nn.LayerNorm(output_dim)
        self.prior_mix_logit = nn.Parameter(torch.tensor(math.log(4.0)))  # sigmoid -> 0.8 prior
        self.scale = width**-0.5

    def forward(self, x: Tensor, window_mask: Tensor | None = None) -> Tensor:
        if x.ndim != 4 or x.shape[2:] != (62, 5):
            raise ValueError(f"Expected EEG DE [B, T, 62, 5], got {tuple(x.shape)}.")

        h = self.input_norm(self.band_projection(x.clamp(-8.0, 8.0)) + self.electrode_embedding)
        if window_mask is not None:
            h = h * window_mask[:, :, None, None].to(h.dtype)

        q, k, v = self.query(h), self.key(h), self.value(h)
        dynamic = (q @ k.transpose(-1, -2) / math.sqrt(h.shape[-1])).softmax(dim=-1)
        prior_mix = self.prior_mix_logit.sigmoid()
        adjacency = prior_mix * self.region_prior + (1.0 - prior_mix) * dynamic

        spatial = torch.einsum("btij,btjd->btid", adjacency, v)
        h = self.graph_norm(h + self.message(spatial))
        h = self.output_norm(h + self.feed_forward(h))
        if window_mask is not None:
            h = h * window_mask[:, :, None, None].to(h.dtype)

        query = self.pool_query.expand(h.shape[0], h.shape[1], -1, -1)
        score = torch.einsum("btcd,btpd->btpc", h, query) * self.scale
        score = score.masked_fill(~self.membership[None, None], torch.finfo(score.dtype).min)
        weights = score.softmax(dim=-1)
        pooled = torch.einsum("btpc,btcd->btpd", weights, h)
        return self.output_layer_norm(self.output_projection(pooled))


class TinySpectrogramEncoder(nn.Module):
    """Lightweight 2D CNN encoder for regional STFT log-power spectrograms."""

    def __init__(self, d_model: int = 24) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(4, 8, kernel_size=1, bias=False),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out = nn.Linear(8, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5 or x.shape[2] != 8:
            raise ValueError(f"Expected spectrogram [B, T, 8, F, Ts], got {tuple(x.shape)}.")
        b, t, r, f, ts = x.shape
        encoded = self.out(self.conv(x.reshape(b * t * r, 1, f, ts)).flatten(1))
        return encoded.float().reshape(b, t, r, -1)


class ConnectivityViewEncoder(nn.Module):
    """Band-weighted functional connectivity encoder over 8x8 inter-regional matrices."""

    def __init__(self, n_bands: int = 5, d_model: int = 24) -> None:
        super().__init__()
        self.band_embed = nn.Parameter(0.02 * torch.randn(n_bands, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, conn: Tensor) -> Tensor:
        if conn.ndim != 5 or conn.shape[2:5] != (5, 8, 8):
            raise ValueError(f"Expected connectivity [B, T, 5, 8, 8], got {tuple(conn.shape)}.")
        return self.norm(torch.einsum("btfij,fd->btid", conn, self.band_embed))


class ViewReliabilityFusion(nn.Module):
    """Attention-weighted reliability fusion across EEG DE, spectrogram, and connectivity views."""

    def __init__(self, d_model: int = 24, n_views: int = 3) -> None:
        super().__init__()
        self.score_vec = nn.Parameter(0.02 * torch.randn(d_model))
        self.view_bias = nn.Parameter(torch.zeros(n_views))

    def forward(self, views: Tensor) -> tuple[Tensor, Tensor]:
        alpha = torch.softmax(
            torch.einsum("btrvd,d->btrv", views, self.score_vec) + self.view_bias, dim=-1
        )
        return (views * alpha.unsqueeze(-1)).sum(dim=3), alpha
