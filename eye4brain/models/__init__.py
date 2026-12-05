"""Model factory and parameter accounting utilities for Eye4Brain."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from torch import nn

from .eye4brain import Eye4Brain
from .quantum import FourQubitProjector
from .unimodal import UnimodalEye4Brain


def build_model(
    model_cfg: Mapping[str, Any],
    num_classes: int,
    eye_dims: Mapping[str, int],
    eeg_views: Sequence[str],
) -> nn.Module:
    """Instantiate Eye4Brain or its unimodal control (P15/P16) from a clean config mapping."""
    cfg = dict(model_cfg)
    active_modality = cfg.pop("active_modality", "both")
    if active_modality == "both":
        return Eye4Brain(
            num_classes=num_classes,
            eye_dims=eye_dims,
            eeg_views=tuple(eeg_views),
            **cfg,
        )
    return UnimodalEye4Brain(
        num_classes=num_classes,
        eye_dims=eye_dims,
        active_modality=active_modality,
        eeg_views=tuple(eeg_views),
        **cfg,
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, classical, and quantum trainable parameter counts."""
    quantum_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, FourQubitProjector)
        for p in m.parameters()
        if p.requires_grad
    }
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    quantum = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) in quantum_ids)
    return {"total": total, "classical": total - quantum, "quantum": quantum}


__all__ = ["Eye4Brain", "UnimodalEye4Brain", "FourQubitProjector", "build_model", "count_parameters"]
