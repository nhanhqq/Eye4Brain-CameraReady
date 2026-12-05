"""Cross-validation splitters: Leave-One-Subject-Out (LOSO) and Subject-Dependent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class FoldSplit:
    """Indices and metadata for a single cross-validation fold."""

    fold: int
    target_subject: int
    protocol: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    normalization_indices: np.ndarray
    source_train_count: int
    target_train_count: int
    target_test_count: int


def split_target_by_trial(
    indices: np.ndarray,
    trial_ids: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    seed: int,
    sessions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a target subject into strictly disjoint, class-balanced (session, trial) groups."""
    indices = np.asarray(indices, dtype=np.int64)
    group_keys = trial_ids if sessions is None else np.column_stack((sessions, trial_ids))
    groups, inverse = np.unique(group_keys[indices], axis=0, return_inverse=True)
    if len(groups) < 2:
        raise ValueError("Subject-dependent split requires at least two target trials.")

    classes = np.unique(labels[indices])
    class_pos = {int(c): i for i, c in enumerate(classes)}
    group_counts = np.zeros((len(groups), len(classes)), dtype=np.float64)
    for gi in range(len(groups)):
        sample_labels = labels[indices[inverse == gi]]
        group_counts[gi] = np.bincount([class_pos[int(x)] for x in sample_labels], minlength=len(classes))

    desired_groups = max(1, min(len(groups) - 1, int(round(fraction * len(groups)))))
    totals = group_counts.sum(axis=0)
    total_samples = float(totals.sum())

    best: tuple[float, np.ndarray] | None = None
    rng = np.random.default_rng(seed)
    n_candidates = max(4096, 128 * len(groups))
    for _ in range(n_candidates):
        chosen = np.sort(rng.choice(len(groups), size=desired_groups, replace=False))
        selected = group_counts[chosen].sum(axis=0)
        n = float(selected.sum())
        class_error = float(np.mean(((selected - fraction * totals) / np.maximum(totals, 1.0)) ** 2))
        sample_error = ((n - fraction * total_samples) / max(total_samples, 1.0)) ** 2
        missing = sum(int(selected[i] == 0 or totals[i] - selected[i] == 0) for i in range(len(classes)))
        score = class_error + 2.0 * sample_error + 10.0 * missing
        if best is None or score < best[0]:
            best = (score, chosen)

    assert best is not None
    chosen_groups = best[1]
    train_mask = np.isin(inverse, chosen_groups)
    target_train = indices[train_mask]
    target_test = indices[~train_mask]
    if set(inverse[train_mask]) & set(inverse[~train_mask]):
        raise RuntimeError("Trial-group leakage detected between train and test splits.")
    return target_train, target_test, groups[chosen_groups]


def leave_one_subject_out_split(arrays: Mapping[str, np.ndarray], fold: int) -> FoldSplit:
    """Cross-subject LOSO split: train on N-1 source subjects, evaluate on held-out subject."""
    subjects = np.unique(arrays["subject"])
    if not (0 <= fold < len(subjects)):
        raise ValueError(f"Fold {fold} out of range for {len(subjects)} subjects.")
    target = int(subjects[fold])
    train_idx = np.flatnonzero(arrays["subject"] != target)
    test_idx = np.flatnonzero(arrays["subject"] == target)
    return FoldSplit(
        fold=fold,
        target_subject=target,
        protocol="cross_subject",
        train_indices=train_idx,
        test_indices=test_idx,
        normalization_indices=train_idx,
        source_train_count=len(train_idx),
        target_train_count=0,
        target_test_count=len(test_idx),
    )


def subject_dependent_trial_split(
    arrays: Mapping[str, np.ndarray],
    fold: int,
    target_train_fraction: float = 0.5,
    seed: int = 7,
    match_cross_normalization: bool = True,
) -> FoldSplit:
    """Subject-dependent split: N-1 sources + 50% disjoint target trials train, rest test."""
    if "trial" not in arrays:
        raise ValueError("Subject-dependent protocol requires 'trial' IDs in the cache.")
    subjects = np.unique(arrays["subject"])
    if not (0 <= fold < len(subjects)):
        raise ValueError(f"Fold {fold} out of range for {len(subjects)} subjects.")
    target = int(subjects[fold])
    source_train = np.flatnonzero(arrays["subject"] != target)
    target_all = np.flatnonzero(arrays["subject"] == target)

    target_train, target_test, _ = split_target_by_trial(
        target_all,
        arrays["trial"],
        arrays["label"],
        fraction=target_train_fraction,
        seed=seed + fold * 1009,
        sessions=arrays.get("session"),
    )
    train_idx = np.concatenate((source_train, target_train))
    norm_idx = source_train if match_cross_normalization else train_idx
    return FoldSplit(
        fold=fold,
        target_subject=target,
        protocol="subject_dependent",
        train_indices=train_idx,
        test_indices=target_test,
        normalization_indices=norm_idx,
        source_train_count=len(source_train),
        target_train_count=len(target_train),
        target_test_count=len(target_test),
    )


def build_fold_split(
    arrays: Mapping[str, np.ndarray],
    fold: int,
    protocol: str,
    target_train_fraction: float = 0.5,
    seed: int = 7,
    match_cross_normalization: bool = True,
) -> FoldSplit:
    """Dispatch to cross-subject LOSO or subject-dependent disjoint-trial split."""
    if protocol == "cross_subject":
        return leave_one_subject_out_split(arrays, fold)
    if protocol == "subject_dependent":
        return subject_dependent_trial_split(
            arrays,
            fold,
            target_train_fraction=target_train_fraction,
            seed=seed,
            match_cross_normalization=match_cross_normalization,
        )
    raise ValueError(f"Unknown evaluation protocol: {protocol!r}. Use 'cross_subject' or 'subject_dependent'.")
