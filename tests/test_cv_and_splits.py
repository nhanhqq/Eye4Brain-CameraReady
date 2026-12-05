"""Unit tests for cross-validation splits, normalization, mixup, and metrics."""

from __future__ import annotations

import numpy as np
import torch

from eye4brain.data import (
    build_fold_split,
    fit_train_normalization,
    normalize_domains,
    split_target_by_trial,
)
from eye4brain.training import aggregate_subject_metrics, classification_metrics, mixup_batch


def test_loso_and_subject_dependent_splits_are_disjoint():
    sessions = np.tile(np.repeat([1, 2, 3], 16), 3)
    trials = np.tile(np.tile(np.repeat(np.arange(1, 9), 2), 3), 3)
    subjects = np.repeat([1, 2, 3], 48)
    labels = (trials - 1) % 4
    arrays = {"subject": subjects, "session": sessions, "trial": trials, "label": labels}

    cs = build_fold_split(arrays, fold=1, protocol="cross_subject")
    assert cs.target_subject == 2
    assert set(subjects[cs.train_indices]) == {1, 3}
    assert set(subjects[cs.test_indices]) == {2}
    assert not (set(cs.train_indices) & set(cs.test_indices))

    sd = build_fold_split(arrays, fold=1, protocol="subject_dependent", target_train_fraction=0.5, seed=7)
    assert sd.target_subject == 2
    assert sd.target_train_count > 0 and sd.target_test_count > 0
    assert not (set(sd.train_indices) & set(sd.test_indices))
    train_target_mask = subjects[sd.train_indices] == 2
    tr_groups = set(zip(sessions[sd.train_indices][train_target_mask], trials[sd.train_indices][train_target_mask]))
    te_groups = set(zip(sessions[sd.test_indices], trials[sd.test_indices]))
    assert not (tr_groups & te_groups)


def test_split_target_by_trial_reproducibility():
    sessions = np.repeat(np.repeat([1, 2, 3], 8), 3)
    trial = np.tile(np.repeat(np.arange(1, 9), 3), 3)
    labels = (trial - 1) % 4
    indices = np.arange(len(labels))
    tr1, te1, g1 = split_target_by_trial(indices, trial, labels, 0.5, seed=7, sessions=sessions)
    tr2, te2, g2 = split_target_by_trial(indices, trial, labels, 0.5, seed=7, sessions=sessions)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(te1, te2)
    np.testing.assert_array_equal(g1, g2)


def test_domain_and_train_normalization():
    rng = np.random.default_rng(42)
    arrays = {
        "eeg_de": rng.normal(loc=5.0, scale=2.0, size=(24, 8, 62, 5)).astype(np.float32),
        "eye_pupil": rng.normal(loc=3.0, scale=0.5, size=(24, 8, 12)).astype(np.float32),
        "eye_gaze": rng.normal(size=(24, 8, 4)).astype(np.float32),
        "eye_fixation": rng.normal(size=(24, 8, 2)).astype(np.float32),
        "eye_saccade": rng.normal(size=(24, 8, 4)).astype(np.float32),
        "eye_blink": rng.normal(size=(24, 8, 9)).astype(np.float32),
        "subject": np.repeat([1, 2], 12),
        "session": np.tile(np.repeat([1, 2], 6), 2),
        "label": np.tile([0, 1, 2, 3], 6),
    }
    normed = normalize_domains(arrays, mode="subject-session")
    assert np.allclose(normed["eeg_de"][:6].mean(axis=(0, 1)), 0.0, atol=1e-4)
    stats = fit_train_normalization(normed, np.arange(12), pool_time=True)
    assert stats["eeg_de"][0].shape == (62, 5)
    assert (stats["eeg_de"][1] > 0).all()


def test_mixup_and_classification_metrics():
    batch = {
        "eeg_de": torch.randn(4, 8, 62, 5),
        "eye": {
            "pupil": torch.randn(4, 8, 12),
            "gaze": torch.randn(4, 8, 4),
            "fixation": torch.randn(4, 8, 2),
            "saccade": torch.randn(4, 8, 4),
            "blink": torch.randn(4, 8, 9),
        },
        "eye_mask": torch.ones(4, 8, 5, dtype=torch.bool),
        "label": torch.tensor([0, 1, 2, 3]),
    }
    mixed, y2, lam = mixup_batch(batch, alpha=0.4)
    assert 0.0 <= lam <= 1.0 and y2.shape == (4,)
    assert mixed["eeg_de"].shape == (4, 8, 62, 5)

    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 5.0]])
    metrics = classification_metrics(logits, batch["label"], num_classes=4, include_roc=True)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["roc_auc_macro_ovr"] == 1.0

    agg = aggregate_subject_metrics(
        [
            {"target_subject": 1, "metrics": metrics},
            {"target_subject": 2, "metrics": metrics},
        ]
    )
    assert agg["num_subjects"] == 2
    assert agg["metrics"]["accuracy"]["mean"] == 1.0
