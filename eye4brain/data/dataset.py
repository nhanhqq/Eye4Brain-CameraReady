"""Canonical .npz dataset loader, domain normalization, and fast tensor batching."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from eye4brain.models.eye_encoder import EYE_GROUP_NAMES

REQUIRED_FIELDS: tuple[str, ...] = (
    "eeg_de",
    "eeg_spec",
    "eeg_conn",
    "eye_pupil",
    "eye_gaze",
    "eye_fixation",
    "eye_saccade",
    "eye_blink",
    "label",
    "subject",
)

FEATURE_FIELDS: tuple[str, ...] = (
    "eeg_de",
    "eeg_spec",
    "eeg_conn",
    "eye_pupil",
    "eye_gaze",
    "eye_fixation",
    "eye_saccade",
    "eye_blink",
)


def load_cached_dataset(
    path: str | Path,
    required_views: Sequence[str] = ("de", "spec", "conn"),
) -> dict[str, np.ndarray]:
    """Load a preprocessed SEED-IV or SEED-V canonical .npz cache and validate array shapes."""
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Preprocessed cache not found at '{cache_path}'. "
            "Run eye4brain/data/preprocess/build_seed_iv.py or build_seed_v.py first."
        )

    unused = {"eeg_" + v for v in ("spec", "conn") if v not in required_views}
    with np.load(cache_path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files if key not in unused}

    required = set(REQUIRED_FIELDS) - unused
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"Cache lacks required fields: {sorted(missing)}")

    n = len(arrays["label"])
    if any(len(arrays[k]) != n for k in required):
        raise ValueError("All dataset arrays must share the same sample count.")
    if arrays["eeg_de"].ndim != 4 or arrays["eeg_de"].shape[2:] != (62, 5):
        raise ValueError(f"eeg_de must have shape [N, T, 62, 5], got {arrays['eeg_de'].shape}.")
    if "eeg_spec" in arrays and (arrays["eeg_spec"].ndim != 5 or arrays["eeg_spec"].shape[2] != 8):
        raise ValueError(f"eeg_spec must have shape [N, T, 8, F, Ts], got {arrays['eeg_spec'].shape}.")
    if "eeg_conn" in arrays and arrays["eeg_conn"].shape[2:] != (5, 8, 8):
        raise ValueError(f"eeg_conn must have shape [N, T, 5, 8, 8], got {arrays['eeg_conn'].shape}.")
    if "window_mask" in arrays:
        mask = arrays["window_mask"]
        if mask.shape != arrays["eeg_de"].shape[:2]:
            raise ValueError("window_mask must match [N, T] sequence dimensions.")
        if not np.isin(mask, (0, 1)).all() or not mask.any(axis=1).all():
            raise ValueError("window_mask must be binary with at least one valid window per sequence.")
    return arrays


def normalize_domains(
    arrays: Mapping[str, np.ndarray],
    mode: str = "subject-session",
) -> dict[str, np.ndarray]:
    """Label-free per-(subject, session) z-score standardization pooled across sequences and time.

    Removes inter-subject and inter-session scale offsets without using any class labels.
    Values are clamped to [-8, 8] to suppress isolated sensor artifacts.
    """
    if mode not in ("source", "subject", "subject-session"):
        raise ValueError(f"Unsupported domain normalization mode: {mode!r}")
    if mode == "source":
        return dict(arrays)

    if mode == "subject-session":
        if "session" not in arrays:
            raise ValueError("subject-session normalization requires 'session' array in cache.")
        domain = np.column_stack((arrays["subject"], arrays["session"]))
    else:
        domain = arrays["subject"][:, None]

    _, inverse = np.unique(domain, axis=0, return_inverse=True)
    result = dict(arrays)

    for key in FEATURE_FIELDS:
        if key not in arrays:
            continue
        output = np.empty_like(arrays[key], dtype=np.float32)
        for group_id in np.unique(inverse):
            idx = np.flatnonzero(inverse == group_id)
            values = arrays[key][idx].astype(np.float32)
            valid = np.isfinite(values)
            if "window_mask" in arrays:
                w = arrays["window_mask"][idx].astype(bool)
                valid &= w.reshape(w.shape + (1,) * (values.ndim - 2))
            if key.startswith("eye_") and "eye_mask" in arrays:
                slot = EYE_GROUP_NAMES.index(key[4:])
                valid &= arrays["eye_mask"][idx, :, slot, None].astype(bool)

            count = valid.sum(axis=(0, 1), keepdims=True)
            mean = np.where(valid, values, 0.0).sum(axis=(0, 1), keepdims=True, dtype=np.float64) / np.maximum(
                count, 1
            )
            centered = np.where(valid, values - mean, 0.0)
            std = np.sqrt((centered**2).sum(axis=(0, 1), keepdims=True) / np.maximum(count, 1)).clip(1e-6)
            output[idx] = np.clip(centered / std, -8.0, 8.0).astype(np.float32)
        result[key] = output
    return result


def fit_train_normalization(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    pool_time: bool = True,
    chunk_size: int = 64,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit streaming mean and standard deviation strictly on training indices."""
    if len(indices) == 0:
        raise ValueError("Training indices must be non-empty.")
    reduce_axes = (0, 1) if pool_time else (0,)
    stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for key in FEATURE_FIELDS:
        if key not in arrays:
            continue
        shape = arrays[key].shape[2:] if pool_time else arrays[key].shape[1:]
        count = np.zeros(shape, dtype=np.int64)
        mean = np.zeros(shape, dtype=np.float64)
        m2 = np.zeros(shape, dtype=np.float64)

        for start in range(0, len(indices), chunk_size):
            selected = indices[start : start + chunk_size]
            values = arrays[key][selected].astype(np.float32)
            valid = np.isfinite(values)
            if "window_mask" in arrays:
                w = arrays["window_mask"][selected].astype(bool)
                valid &= w.reshape(w.shape + (1,) * (values.ndim - 2))
            if key.startswith("eye_") and "eye_mask" in arrays:
                slot = EYE_GROUP_NAMES.index(key[4:])
                g = arrays["eye_mask"][selected, :, slot].astype(bool)
                valid &= g.reshape(g.shape + (1,) * (values.ndim - 2))

            nc = valid.sum(axis=reduce_axes)
            clean = np.where(valid, values, 0.0)
            cm = clean.sum(axis=reduce_axes, dtype=np.float64) / np.maximum(nc, 1)
            delta = cm - mean
            total = count + nc
            centered = np.where(valid, values - cm, 0.0)
            cm2 = (
                np.einsum("nt...,nt...->...", centered, centered)
                if pool_time
                else np.einsum("n...,n...->...", centered, centered)
            )
            m2 += cm2 + delta * delta * count * nc / np.maximum(total, 1)
            mean += delta * nc / np.maximum(total, 1)
            count = total

        std = np.sqrt(m2 / np.maximum(count, 1)).clip(1e-6)
        mean = np.where(count > 0, mean, 0.0)
        std = np.where(count > 0, std, 1.0)
        stats[key] = (mean.astype(np.float32), std.astype(np.float32))
    return stats


class Eye4BrainDataset(Dataset):
    """Standard PyTorch Dataset wrapper over cached multimodal arrays."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        indices: np.ndarray,
        normalization: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalization = normalization or {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        j = int(self.indices[i])
        arr = self.arrays

        def get_feature(key: str) -> torch.Tensor:
            x = arr[key][j].astype(np.float32, copy=False)
            if key in self.normalization:
                mean, std = self.normalization[key]
                x = (x - mean) / std
            return torch.from_numpy(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).copy())

        mask = (
            arr["eye_mask"][j]
            if "eye_mask" in arr
            else np.ones((arr["eye_pupil"].shape[1], 5), dtype=np.float32)
        )
        sample: dict[str, Any] = {
            "eeg_de": get_feature("eeg_de"),
            "eye": {name: get_feature(f"eye_{name}") for name in EYE_GROUP_NAMES},
            "eye_mask": torch.from_numpy(mask.astype(np.float32, copy=False).copy()),
            "label": torch.tensor(int(arr["label"][j]), dtype=torch.long),
            "subject": torch.tensor(int(arr["subject"][j]), dtype=torch.long),
            "session": torch.tensor(int(arr["session"][j]) if "session" in arr else 0, dtype=torch.long),
        }
        for key in ("eeg_spec", "eeg_conn"):
            if key in arr:
                sample[key] = get_feature(key)
        if "window_mask" in arr:
            sample["window_mask"] = torch.from_numpy(arr["window_mask"][j].astype(bool, copy=False).copy())
        return sample


class TensorStore:
    """Device-resident tensor cache for fast zero-copy multimodal mini-batching."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        normalization: Mapping[str, tuple[np.ndarray, np.ndarray]],
        device: torch.device | str,
        active_modality: str = "both",
    ) -> None:
        self.device = torch.device(device)

        def is_active(key: str) -> bool:
            if active_modality == "eye" and key.startswith("eeg_"):
                return False
            if active_modality == "eeg" and key.startswith("eye_"):
                return False
            return True

        self.arrays = {
            k: torch.as_tensor(v, device=self.device)
            for k, v in arrays.items()
            if np.issubdtype(v.dtype, np.number) and is_active(k)
        }
        self.normalization = {
            k: (torch.as_tensor(m, device=self.device), torch.as_tensor(s, device=self.device))
            for k, (m, s) in normalization.items()
        }

    def batch(self, indices: torch.Tensor) -> dict[str, Any]:
        def feature(key: str) -> torch.Tensor:
            val = self.arrays[key].index_select(0, indices).float()
            if key in self.normalization:
                mean, std = self.normalization[key]
                val = (val - mean) / std
            return torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)

        out: dict[str, Any] = {
            k: feature(k) for k in ("eeg_de", "eeg_spec", "eeg_conn") if k in self.arrays
        }
        out["eye"] = {n: feature(f"eye_{n}") for n in EYE_GROUP_NAMES if f"eye_{n}" in self.arrays}
        for key in ("label", "subject", "session", "trial"):
            if key in self.arrays:
                out[key] = self.arrays[key].index_select(0, indices).long()
        if "window_mask" in self.arrays:
            out["window_mask"] = self.arrays["window_mask"].index_select(0, indices).bool()
        if "eye_mask" in self.arrays:
            out["eye_mask"] = self.arrays["eye_mask"].index_select(0, indices).float()
        else:
            ref = out["eeg_de"] if "eeg_de" in out else next(iter(out["eye"].values()))
            out["eye_mask"] = torch.ones((*ref.shape[:2], 5), device=self.device)
        return out


class TensorBatchLoader:
    """Lightweight iterable mini-batch loader backed by TensorStore."""

    def __init__(
        self,
        store: TensorStore,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.store = store
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.indices = torch.as_tensor(indices, dtype=torch.long, device=store.device)

    def __len__(self) -> int:
        return math.ceil(len(self.indices) / self.batch_size)

    def __iter__(self):
        idx = self.indices
        if self.shuffle:
            idx = idx[torch.randperm(len(idx), device=idx.device)]
        for chunk in idx.split(self.batch_size):
            yield self.store.batch(chunk)
