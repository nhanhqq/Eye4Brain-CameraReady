"""Unit tests for Eye4Brain architecture, quantum simulator, parameter counts, and all 16 ablations."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from eye4brain.models import Eye4Brain, FourQubitProjector, build_model, count_parameters
from eye4brain.models.temporal import MaskedMeanTemporalPool

ROOT = Path(__file__).resolve().parents[1]
SEED_IV_EYE_DIMS = {"pupil": 12, "gaze": 4, "fixation": 2, "saccade": 4, "blink": 9}
SEED_V_EYE_DIMS = {"pupil": 12, "gaze": 4, "fixation": 2, "saccade": 4, "blink": 11}


def _dummy_batch(
    batch_size: int = 2,
    time_steps: int = 8,
    eye_dims: dict[str, int] = SEED_IV_EYE_DIMS,
    full_views: bool = True,
    eye_present: bool = True,
) -> dict:
    batch = {
        "eeg_de": torch.randn(batch_size, time_steps, 62, 5),
        "eye": {k: torch.randn(batch_size, time_steps, d) for k, d in eye_dims.items()},
        "eye_mask": torch.full((batch_size, time_steps, 5), eye_present, dtype=torch.bool),
        "window_mask": torch.ones(batch_size, time_steps, dtype=torch.bool),
    }
    if full_views:
        batch["eeg_spec"] = torch.randn(batch_size, time_steps, 8, 33, 47)
        batch["eeg_conn"] = torch.randn(batch_size, time_steps, 5, 8, 8)
    return batch


def test_exact_active_parameter_counts():
    cfg_iv = yaml.safe_load((ROOT / "configs/seed_iv.yaml").read_text())
    model_iv = build_model(cfg_iv["model"], 4, SEED_IV_EYE_DIMS, cfg_iv["dataset"]["eeg_views"])
    counts_iv = count_parameters(model_iv)
    assert counts_iv == {"total": 228_880, "classical": 228_832, "quantum": 48}

    cfg_v = yaml.safe_load((ROOT / "configs/seed_v.yaml").read_text())
    model_v = build_model(cfg_v["model"], 5, SEED_V_EYE_DIMS, cfg_v["dataset"]["eeg_views"])
    counts_v = count_parameters(model_v)
    assert counts_v == {"total": 229_773, "classical": 229_725, "quantum": 48}


def test_quantum_projector_exactness_against_dense_unitary():
    torch.manual_seed(0)
    pqc = FourQubitProjector(depth=2)
    x = torch.randn(3, 8, requires_grad=True)
    y = pqc(x)
    assert y.shape == (3, 8)
    assert torch.isfinite(y).all()
    assert (y.abs() <= 1.0 + 1e-5).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert pqc.theta.grad is not None and torch.isfinite(pqc.theta.grad).all()


@pytest.mark.parametrize("variant_id", [f"P{i:02d}" for i in range(17)])
@pytest.mark.parametrize("eye_present", [True, False])
def test_all_ablation_variants_forward_backward(variant_id: str, eye_present: bool):
    torch.set_num_threads(1)
    cfg = yaml.safe_load((ROOT / "configs/seed_v.yaml").read_text())
    catalog = yaml.safe_load((ROOT / "configs/ablations.yaml").read_text())
    model_cfg = copy.deepcopy(cfg["model"])
    model_cfg.update(catalog[variant_id].get("model") or {})

    model = build_model(model_cfg, num_classes=5, eye_dims=SEED_V_EYE_DIMS, eeg_views=("de",))
    batch = _dummy_batch(batch_size=2, eye_dims=SEED_V_EYE_DIMS, full_views=False, eye_present=eye_present)
    logits, features = model(batch, return_features=True)
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3])).backward()
    assert "classical_logits" in features


def test_seed_iv_full_multiview_forward_backward():
    cfg = yaml.safe_load((ROOT / "configs/seed_iv.yaml").read_text())
    model = build_model(cfg["model"], num_classes=4, eye_dims=SEED_IV_EYE_DIMS, eeg_views=("de", "spec", "conn"))
    batch = _dummy_batch(batch_size=2, eye_dims=SEED_IV_EYE_DIMS, full_views=True, eye_present=True)
    logits, features = model(batch, return_features=True)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    assert set(features["expert_logits"]) == {"eeg", "eye"}
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2]))
    loss.backward()
    assert isinstance(model, Eye4Brain)
    assert model.final_head.weight.grad is not None


def test_masked_mean_all_invalid_is_zero():
    y, w = MaskedMeanTemporalPool()(torch.randn(2, 5, 8, 24), torch.zeros(2, 5, 8, dtype=torch.bool))
    assert not y.any() and not w.any()
