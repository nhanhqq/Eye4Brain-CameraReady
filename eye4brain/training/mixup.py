"""Mask-aware multimodal Mixup augmentation."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor

from eye4brain.models.eye_encoder import EYE_GROUP_NAMES


def mixup_batch(batch: Mapping[str, Any], alpha: float) -> tuple[dict[str, Any], Tensor, float]:
    """Apply Beta(alpha, alpha) Mixup across EEG views and eye groups while intersecting masks."""
    if alpha <= 0.0:
        return dict(batch), batch["label"], 1.0

    lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
    perm = torch.randperm(len(batch["label"]), device=batch["label"].device)

    mixed: dict[str, Any] = dict(batch)
    for key in ("eeg_de", "eeg_spec", "eeg_conn"):
        if key in batch:
            mixed[key] = lam * batch[key] + (1.0 - lam) * batch[key][perm]

    window_mask = batch.get("window_mask")
    if window_mask is not None:
        mixed["window_mask"] = window_mask.bool() & window_mask[perm].bool()

    eye_mask = batch.get("eye_mask")
    if eye_mask is not None:
        mixed["eye_mask"] = eye_mask.bool() & eye_mask[perm].bool()
        if window_mask is not None:
            mixed["eye_mask"] = mixed["eye_mask"] & mixed["window_mask"][:, :, None]

    mixed_eye: dict[str, Tensor] = {}
    for name, value in batch["eye"].items():
        slot = EYE_GROUP_NAMES.index(name)
        blended = lam * value + (1.0 - lam) * value[perm]
        if eye_mask is not None:
            blended = blended.masked_fill(~mixed["eye_mask"][:, :, slot, None], 0.0)
        mixed_eye[name] = blended
    mixed["eye"] = mixed_eye
    return mixed, batch["label"][perm], lam
