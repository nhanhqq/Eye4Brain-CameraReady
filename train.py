#!/usr/bin/env python3
"""Clean cross-validation entry point for Eye4Brain (SEED-IV & SEED-V).

Examples:
    # Full 15-fold cross-subject LOSO on SEED-IV (seeds 7 and 42)
    python train.py --config configs/seed_iv.yaml --protocol cross_subject

    # Subject-dependent disjoint-trial CV on SEED-V
    python train.py --config configs/seed_v.yaml --protocol subject_dependent

    # Run any component ablation variant (P01–P16) under identical full protocol
    python train.py --config configs/seed_iv.yaml --protocol cross_subject --variant P05

    # Run a single fold with custom hyperparameters
    python train.py --config configs/seed_iv.yaml --fold 0 --seeds 7 --epochs 150 --lr 1e-3
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from eye4brain.data import (
    TensorBatchLoader,
    TensorStore,
    build_fold_split,
    fit_train_normalization,
    load_cached_dataset,
    normalize_domains,
)
from eye4brain.models import build_model, count_parameters
from eye4brain.training import aggregate_subject_metrics, build_optimizer_and_scheduler, train_fold


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path, variant: str = "P00") -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = yaml.safe_load(Path(config_path).read_text())
    ablation_path = Path(config_path).resolve().parent / "ablations.yaml"
    variant_info: dict[str, Any] = {"id": variant, "name": "Full Eye4Brain"}
    if ablation_path.is_file():
        catalog = yaml.safe_load(ablation_path.read_text())
        if variant not in catalog:
            raise ValueError(f"Unknown variant {variant!r}. Choose from: {sorted(catalog)}")
        entry = catalog[variant]
        variant_info = {"id": variant, "name": entry["name"], "description": entry["description"]}
        cfg["model"].update(entry.get("model") or {})
        cfg["training"].update(entry.get("training") or {})
    return cfg, variant_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate Eye4Brain with Cross-Validation.")
    p.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/seed_iv.yaml)")
    p.add_argument(
        "--protocol",
        choices=("cross_subject", "subject_dependent"),
        default=None,
        help="Override evaluation protocol in config",
    )
    p.add_argument("--variant", default="P00", help="Ablation catalog ID (P00=Full Eye4Brain, P01–P16)")
    p.add_argument("--cache", default=None, help="Override path to preprocessed .npz cache")
    p.add_argument("--output", default="outputs", help="Root output directory for checkpoints and metrics")
    p.add_argument("--fold", type=int, default=None, help="Run only one fold index (default: all folds)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds (default from config)")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu")
    # Common hyperparameter overrides
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--warmup-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--quantum-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--mixup-alpha", type=float, default=None)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    return p.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    cfg, variant_info = load_config(args.config, args.variant)

    # Apply CLI overrides cleanly
    if args.protocol is not None:
        cfg["evaluation"]["protocol"] = args.protocol
    if args.cache is not None:
        cfg["dataset"]["cache_path"] = args.cache
    if args.seeds is not None:
        cfg["training"]["seeds"] = list(args.seeds)
    for cli_key, cfg_key in (
        ("epochs", "epochs"),
        ("warmup_epochs", "warmup_epochs"),
        ("batch_size", "batch_size"),
        ("lr", "lr"),
        ("quantum_lr", "quantum_lr"),
        ("weight_decay", "weight_decay"),
        ("dropout", "dropout"),
        ("mixup_alpha", "mixup_alpha"),
        ("label_smoothing", "label_smoothing"),
        ("grad_clip", "grad_clip"),
    ):
        val = getattr(args, cli_key)
        if val is not None:
            if cfg_key == "dropout":
                cfg["model"]["dropout"] = val
            else:
                cfg["training"][cfg_key] = val

    device = resolve_device(args.device)
    ds_cfg = cfg["dataset"]
    norm_cfg = cfg["normalization"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    protocol = eval_cfg["protocol"]

    print(
        f"[Eye4Brain] Dataset={ds_cfg['name']} | Protocol={protocol} | "
        f"Variant={variant_info['id']} ({variant_info['name']}) | Device={device}"
    )

    arrays = load_cached_dataset(ds_cfg["cache_path"], required_views=ds_cfg["eeg_views"])
    arrays = normalize_domains(arrays, mode=norm_cfg["domain_mode"])

    subjects = np.unique(arrays["subject"])
    folds = [args.fold] if args.fold is not None else list(range(len(subjects)))
    seeds = [int(s) for s in train_cfg["seeds"]]
    eye_dims = {name: int(arrays[f"eye_{name}"].shape[-1]) for name in ("pupil", "gaze", "fixation", "saccade", "blink")}
    num_classes = int(arrays["label"].max()) + 1

    exp_dir = Path(args.output) / ds_cfg["name"] / protocol / variant_info["id"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    fold_records: list[dict[str, Any]] = []

    for fold in folds:
        for seed in seeds:
            set_seed(seed)
            split = build_fold_split(
                arrays,
                fold=fold,
                protocol=protocol,
                target_train_fraction=float(eval_cfg.get("target_train_fraction", 0.5)),
                seed=seed,
                match_cross_normalization=bool(norm_cfg.get("match_cross_normalization", True)),
            )

            norm_stats = fit_train_normalization(
                arrays, split.normalization_indices, pool_time=bool(norm_cfg.get("pool_time", True))
            )
            active_modality = cfg["model"].get("active_modality", "both")
            store = TensorStore(arrays, norm_stats, device=device, active_modality=active_modality)
            train_loader = TensorBatchLoader(store, split.train_indices, train_cfg["batch_size"], shuffle=True)
            test_loader = TensorBatchLoader(store, split.test_indices, train_cfg["batch_size"], shuffle=False)

            model = build_model(
                copy.deepcopy(cfg["model"]),
                num_classes=num_classes,
                eye_dims=eye_dims,
                eeg_views=ds_cfg["eeg_views"],
            ).to(device)
            param_counts = count_parameters(model)

            optimizer, scheduler = build_optimizer_and_scheduler(
                model,
                lr=float(train_cfg["lr"]),
                quantum_lr=float(train_cfg["quantum_lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
                epochs=int(train_cfg["epochs"]),
                warmup_epochs=int(train_cfg["warmup_epochs"]),
            )

            run_dir = exp_dir / f"fold_{fold:02d}_seed_{seed}"
            metadata = {
                "dataset": ds_cfg["name"],
                "protocol": protocol,
                "variant": variant_info,
                "fold": fold,
                "target_subject": split.target_subject,
                "seed": seed,
                "source_train_samples": split.source_train_count,
                "target_train_samples": split.target_train_count,
                "target_test_samples": split.target_test_count,
                "parameters": param_counts,
            }
            record = train_fold(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                num_classes=num_classes,
                run_dir=run_dir,
                train_cfg=train_cfg,
                metadata=metadata,
            )
            fold_records.append(record)
            m = record["metrics"]
            print(
                f"  Fold {fold:02d} (Subject {split.target_subject:02d}) | Seed {seed:2d} | "
                f"Best Epoch {record['best_epoch']:3d} | "
                f"Acc={m['accuracy']*100:.2f}% | Macro-F1={m['macro_f1']*100:.2f}% | "
                f"AUC={m['roc_auc_macro_ovr']*100:.2f}%"
            )

    cv_summary = aggregate_subject_metrics(fold_records)
    cv_summary["dataset"] = ds_cfg["name"]
    cv_summary["protocol"] = protocol
    cv_summary["variant"] = variant_info
    (exp_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2))

    acc = cv_summary["metrics"]["accuracy"]
    f1 = cv_summary["metrics"]["macro_f1"]
    auc = cv_summary["metrics"]["roc_auc_macro_ovr"]
    print(
        f"\n[CV Summary] {ds_cfg['name'].upper()} ({protocol}, {variant_info['id']}): "
        f"Acc = {acc['mean']*100:.2f} ± {acc['sd']*100:.2f}% | "
        f"Macro-F1 = {f1['mean']*100:.2f} ± {f1['sd']*100:.2f}% | "
        f"Macro OVR AUC = {auc['mean']*100:.2f} ± {auc['sd']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
