"""True single-modality Eye4Brain controls (P15: Eye-only, P16: EEG-only)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from .eeg_encoder import (
    DEFAULT_REGIONS,
    ConnectivityViewEncoder,
    DEViewEncoder,
    FixedRegionPool,
    SpatialGraphEncoder,
    TinySpectrogramEncoder,
    ViewReliabilityFusion,
)
from .eye_encoder import EyeMultiViewEncoder
from .fusion import ChannelResidual
from .temporal import MaskedMeanTemporalPool, TinyTemporalMixer


class UnimodalEye4Brain(nn.Module):
    """Single-modality Eye4Brain baseline with zero modules or inputs from the absent sensor."""

    def __init__(
        self,
        num_classes: int,
        eye_dims: Mapping[str, int],
        active_modality: str,
        eeg_views: Sequence[str] = ("de",),
        representation_dim: int = 24,
        dropout: float = 0.5,
        graph_eeg: bool = True,
        eye_amplitude_residual: bool = True,
        eye_raw_residual: bool = True,
        fusion_hidden: int = 64,
        feature_hidden: int = 64,
        separate_feature_fusion: bool = True,
        statistics_hidden: int = 128,
        channel_hidden: int = 16,
        channel_scale_init: float = 0.1,
        temporal_pool: str = "mixer",
        **unused: Any,
    ) -> None:
        super().__init__()
        if active_modality not in ("eeg", "eye"):
            raise ValueError("active_modality must be 'eeg' or 'eye'.")
        self.active_modality = active_modality
        self.num_classes = int(num_classes)
        self.eeg_views = tuple(eeg_views)
        d = int(representation_dim)

        if active_modality == "eeg":
            self.graph: SpatialGraphEncoder | None = (
                SpatialGraphEncoder(DEFAULT_REGIONS, dropout=dropout, output_dim=d) if graph_eeg else None
            )
            if self.graph is None:
                self.region_pool = FixedRegionPool(DEFAULT_REGIONS)
                self.de_encoder = DEViewEncoder(d)
            if self.eeg_views != ("de",):
                self.spec_encoder = TinySpectrogramEncoder(d)
                self.conn_encoder = ConnectivityViewEncoder(d_model=d)
                self.view_fusion = ViewReliabilityFusion(d_model=d)
            self.channel: ChannelResidual | None = (
                ChannelResidual(DEFAULT_REGIONS, width=channel_hidden, scale_init=channel_scale_init)
                if channel_hidden > 0
                else None
            )
            n_tokens, raw_dim = 8, 310
        else:
            self.eye_encoder = EyeMultiViewEncoder(
                eye_dims, d, amplitude_residual=eye_amplitude_residual, raw_residual=eye_raw_residual
            )
            self.eye_dims = {k: int(v) for k, v in eye_dims.items()}
            n_tokens, raw_dim = 5, sum(self.eye_dims.values())

        self.temporal: nn.Module = (
            MaskedMeanTemporalPool() if temporal_pool == "masked-mean" else TinyTemporalMixer(d)
        )
        self.representation = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 16, bias=False), nn.GELU())
        self.classical_head = nn.Linear(16, self.num_classes)
        self.final_head = nn.Linear(16, self.num_classes)

        self.token_fusion: nn.Sequential | None = (
            nn.Sequential(
                nn.LayerNorm(n_tokens * d),
                nn.Linear(n_tokens * d, fusion_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden, 16),
            )
            if fusion_hidden > 0
            else None
        )
        if self.token_fusion is not None:
            self.token_scale = nn.Parameter(torch.tensor(0.1))

        raw_hidden = 64 if separate_feature_fusion else feature_hidden
        self.raw_fusion: nn.Sequential | None = (
            nn.Sequential(
                nn.LayerNorm(raw_dim),
                nn.Linear(raw_dim, raw_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(raw_hidden, 16),
            )
            if raw_hidden > 0
            else None
        )
        if self.raw_fusion is not None:
            self.raw_scale = nn.Parameter(torch.tensor(0.1))

        self.statistics: nn.Sequential | None = (
            nn.Sequential(
                nn.LayerNorm(2 * raw_dim),
                nn.Linear(2 * raw_dim, statistics_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(statistics_hidden, self.num_classes),
            )
            if statistics_hidden > 0
            else None
        )
        if self.statistics is not None:
            self.statistics_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, batch: Mapping[str, Any], return_features: bool = False
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        window = batch.get("window_mask")
        if self.active_modality == "eeg":
            raw = batch["eeg_de"]
            h = self.graph(raw, window) if self.graph is not None else self.de_encoder(self.region_pool(raw))
            if self.eeg_views != ("de",):
                h, _ = self.view_fusion(
                    torch.stack((h, self.spec_encoder(batch["eeg_spec"]), self.conn_encoder(batch["eeg_conn"])), dim=3)
                )
            temporal_mask = None if window is None else window[:, None, :].expand(-1, 8, -1).bool()
            values = raw.flatten(2)
            raw_mask = (
                torch.ones_like(values, dtype=torch.bool)
                if window is None
                else window[:, :, None].expand_as(values).bool()
            )
        else:
            eye_mask = batch.get("eye_mask")
            h = self.eye_encoder(batch["eye"], eye_mask)
            temporal_mask = None if eye_mask is None else eye_mask.permute(0, 2, 1).bool()
            if window is not None:
                win_eye = window[:, None, :].expand(-1, 5, -1).bool()
                temporal_mask = win_eye if temporal_mask is None else temporal_mask & win_eye
            values = torch.cat([batch["eye"][n] for n in self.eye_encoder.names], dim=-1)
            raw_mask = (
                torch.ones_like(values, dtype=torch.bool)
                if temporal_mask is None
                else torch.cat(
                    [
                        temporal_mask[:, i, :, None].expand(-1, -1, self.eye_dims[n])
                        for i, n in enumerate(self.eye_encoder.names)
                    ],
                    dim=-1,
                )
            )

        pooled, attention = self.temporal(h.permute(0, 2, 1, 3), temporal_mask)
        valid = (
            torch.ones(pooled.shape[:2], device=pooled.device, dtype=torch.bool)
            if temporal_mask is None
            else temporal_mask.any(dim=-1)
        )
        summary = (pooled * valid[:, :, None]).sum(dim=1) / valid.sum(dim=-1, keepdim=True).clamp_min(1)
        latent = self.representation(summary)

        if self.token_fusion is not None:
            latent = latent + self.token_scale * self.token_fusion(pooled.flatten(1))

        mask = raw_mask.to(values.dtype)
        count = mask.sum(dim=1).clamp_min(1)
        mean = values.masked_fill(~raw_mask, 0.0).sum(dim=1) / count
        if self.raw_fusion is not None:
            latent = latent + self.raw_scale * self.raw_fusion(mean.clamp(-8.0, 8.0))
        if self.active_modality == "eeg" and self.channel is not None:
            latent = latent + self.channel(batch["eeg_de"], window)

        classical = self.classical_head(latent)
        logits = self.final_head(latent)
        if self.statistics is not None:
            variance = ((values - mean[:, None, :]).square() * mask).sum(dim=1) / count
            std = variance.clamp_min(1e-8).sqrt()
            logits = logits + self.statistics_scale * self.statistics(torch.cat((mean, std), dim=-1))

        if not return_features:
            return logits
        return logits, {
            "classical_logits": classical,
            "z_c": latent,
            "z_h": latent,
            "time_attention": attention,
        }
