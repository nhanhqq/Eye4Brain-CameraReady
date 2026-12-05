"""Semantic multi-group eye-movement feature encoder."""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

EYE_GROUP_NAMES: tuple[str, ...] = ("pupil", "gaze", "fixation", "saccade", "blink")


class EyeGroupProjector(nn.Module):
    """Project one eye-movement feature group with an optional unnormalized amplitude residual."""

    def __init__(self, in_dim: int, d_model: int = 24, amplitude_residual: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, d_model, bias=False)
        self.amplitude_proj = nn.Linear(in_dim, d_model, bias=False) if amplitude_residual else None
        self.amplitude_scale = (
            nn.Parameter(torch.full((d_model,), 0.05)) if amplitude_residual else None
        )

    def forward(self, x: Tensor) -> Tensor:
        encoded = self.proj(self.norm(x))
        if self.amplitude_proj is not None and self.amplitude_scale is not None:
            encoded = encoded + self.amplitude_scale * self.amplitude_proj(x)
        return torch.tanh(encoded)


class EyeMultiViewEncoder(nn.Module):
    """Encode five semantic ocular groups (pupil, gaze, fixation, saccade, blink) into tokens.

    Optionally augments per-group tokens with a compact joint raw-feature residual pathway
    that preserves cross-group eye cues while respecting per-window group validity masks.
    """

    names: tuple[str, ...] = EYE_GROUP_NAMES

    def __init__(
        self,
        eye_dims: Mapping[str, int],
        d_model: int = 24,
        amplitude_residual: bool = True,
        raw_residual: bool = True,
        group_encoder: bool = True,
    ) -> None:
        super().__init__()
        missing = set(self.names) - set(eye_dims)
        if missing:
            raise ValueError(f"eye_dims missing semantic groups: {sorted(missing)}")

        self.eye_dims = {name: int(eye_dims[name]) for name in self.names}
        self.group_encoder = bool(group_encoder)
        if self.group_encoder:
            self.projectors = nn.ModuleDict(
                {
                    name: EyeGroupProjector(self.eye_dims[name], d_model, amplitude_residual)
                    for name in self.names
                }
            )
        else:
            self.flat_projector = EyeGroupProjector(
                sum(self.eye_dims.values()), d_model, amplitude_residual
            )

        self.raw_residual = bool(raw_residual)
        if self.raw_residual:
            raw_dim = sum(self.eye_dims.values())
            raw_hidden = max(16, 2 * d_model)
            self.raw_norm = nn.LayerNorm(raw_dim)
            self.raw_projector = nn.Sequential(
                nn.Linear(raw_dim, raw_hidden, bias=False),
                nn.GELU(),
                nn.Linear(raw_hidden, d_model, bias=False),
            )
            self.raw_amplitude = nn.Linear(raw_dim, d_model, bias=False)
            self.raw_scale = nn.Parameter(torch.tensor(0.05))
            self.raw_group_gate = nn.Parameter(torch.ones(1, 1, len(self.names), 1))

    def forward(self, eye: Mapping[str, Tensor], mask: Tensor | None = None) -> Tensor:
        missing = set(self.names) - set(eye)
        if missing:
            raise ValueError(f"Batch missing eye groups: {sorted(missing)}")

        if self.group_encoder:
            tokens = torch.stack([self.projectors[n](eye[n]) for n in self.names], dim=2)
        else:
            parts = [
                eye[name] if mask is None else eye[name] * mask[:, :, i, None].to(eye[name].dtype)
                for i, name in enumerate(self.names)
            ]
            joint = self.flat_projector(torch.cat(parts, dim=-1))
            tokens = joint.unsqueeze(2).expand(-1, -1, len(self.names), -1)

        if self.raw_residual:
            raw = torch.cat([eye[n] for n in self.names], dim=-1)
            if mask is not None:
                raw_mask = torch.cat(
                    [
                        mask[:, :, i : i + 1].expand(-1, -1, self.eye_dims[name])
                        for i, name in enumerate(self.names)
                    ],
                    dim=-1,
                )
                raw = raw * raw_mask.to(raw.dtype)
            raw_token = self.raw_projector(self.raw_norm(raw)) + self.raw_amplitude(raw)
            tokens = tokens + self.raw_scale * self.raw_group_gate * raw_token.unsqueeze(2)

        if mask is not None:
            if mask.shape != tokens.shape[:3]:
                raise ValueError(f"eye_mask must have shape [B, T, 5], got {tuple(mask.shape)}.")
            tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        return tokens
