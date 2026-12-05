"""Clean training and evaluation loop for Eye4Brain."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from eye4brain.models.quantum import FourQubitProjector

from .metrics import classification_metrics
from .mixup import mixup_batch


def _to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj.to(device, non_blocking=True) if torch.is_tensor(obj) else obj


def build_optimizer_and_scheduler(
    model: nn.Module,
    lr: float = 1e-3,
    quantum_lr: float = 3e-4,
    weight_decay: float = 0.01,
    epochs: int = 150,
    warmup_epochs: int = 10,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Create AdamW optimizer (separate LR for quantum circuits) + Linear Warmup + Cosine Annealing."""
    quantum_params = [
        p
        for module in model.modules()
        if isinstance(module, FourQubitProjector)
        for p in module.parameters()
        if p.requires_grad
    ]
    quantum_ids = {id(p) for p in quantum_params}
    classical_params = [p for p in model.parameters() if p.requires_grad and id(p) not in quantum_ids]

    param_groups = [{"params": classical_params, "lr": lr}]
    if quantum_params:
        param_groups.append({"params": quantum_params, "lr": quantum_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    if warmup_epochs > 0 and epochs <= warmup_epochs:
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0 / warmup_epochs, total_iters=warmup_epochs
        )
    elif warmup_epochs > 0:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1.0 / warmup_epochs, total_iters=warmup_epochs
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs),
            ],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return optimizer, scheduler


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    num_classes: int,
    include_roc: bool = False,
) -> dict[str, Any]:
    """Evaluate model on a loader and return complete multiclass classification metrics."""
    model.eval()
    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []
    for batch in loader:
        batch = _to_device(batch, device)
        all_logits.append(model(batch))
        all_labels.append(batch["label"])
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return classification_metrics(logits, labels, num_classes, include_roc=include_roc)


def _mixup_ce(
    logits: Tensor,
    labels_a: Tensor,
    labels_b: Tensor,
    lam: float,
    label_smoothing: float,
    use_mixup: bool,
) -> Tensor:
    loss = lam * F.cross_entropy(logits, labels_a, label_smoothing=label_smoothing)
    if use_mixup:
        loss = loss + (1.0 - lam) * F.cross_entropy(logits, labels_b, label_smoothing=label_smoothing)
    return loss


def train_fold(
    model: nn.Module,
    train_loader: Any,
    test_loader: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    num_classes: int,
    run_dir: Path,
    train_cfg: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Train one cross-validation fold for `epochs` and save best checkpoint and metrics."""
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(train_cfg["epochs"])
    mixup_alpha = float(train_cfg.get("mixup_alpha", 0.0))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    expert_aux_weight = float(train_cfg.get("expert_aux_weight", 0.0))
    classical_aux_weight = float(train_cfg.get("classical_aux_weight", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    use_aux = expert_aux_weight > 0.0 or classical_aux_weight > 0.0

    best_acc = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    history_fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "test_accuracy",
        "test_macro_f1",
        "test_balanced_accuracy",
        "test_roc_auc_macro_ovr",
        "epoch_seconds",
    ]

    with (run_dir / "history.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=history_fields)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            loss_sum = 0.0
            correct = 0.0
            total = 0

            for batch in train_loader:
                batch = _to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                mixed, second_labels, lam = mixup_batch(batch, mixup_alpha)
                use_mixup = mixup_alpha > 0.0

                if use_aux:
                    logits, feats = model(mixed, return_features=True)
                else:
                    logits = model(mixed)
                    feats = {}

                loss = _mixup_ce(logits, mixed["label"], second_labels, lam, label_smoothing, use_mixup)

                if expert_aux_weight > 0.0 and "expert_logits" in feats:
                    exp_losses = [
                        _mixup_ce(exp_l, mixed["label"], second_labels, lam, label_smoothing, use_mixup)
                        for exp_l in feats["expert_logits"].values()
                    ]
                    loss = loss + expert_aux_weight * torch.stack(exp_losses).mean()

                if classical_aux_weight > 0.0 and "classical_logits" in feats:
                    cls_loss = _mixup_ce(
                        feats["classical_logits"], mixed["label"], second_labels, lam, label_smoothing, use_mixup
                    )
                    loss = loss + classical_aux_weight * cls_loss

                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()

                bs = len(mixed["label"])
                loss_sum += float(loss.detach().item()) * bs
                preds = logits.detach().argmax(dim=-1)
                if use_mixup:
                    correct += lam * float((preds == mixed["label"]).sum().item()) + (1.0 - lam) * float(
                        (preds == second_labels).sum().item()
                    )
                else:
                    correct += float((preds == mixed["label"]).sum().item())
                total += bs

            scheduler.step()
            metrics = evaluate(model, test_loader, device, num_classes, include_roc=False)
            elapsed = time.perf_counter() - t0

            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": round(loss_sum / max(total, 1), 5),
                    "train_accuracy": round(correct / max(total, 1), 5),
                    "test_accuracy": round(metrics["accuracy"], 5),
                    "test_macro_f1": round(metrics["macro_f1"], 5),
                    "test_balanced_accuracy": round(metrics["balanced_accuracy"], 5),
                    "test_roc_auc_macro_ovr": (
                        round(metrics["roc_auc_macro_ovr"], 5)
                        if metrics["roc_auc_macro_ovr"] is not None
                        else ""
                    ),
                    "epoch_seconds": round(elapsed, 3),
                }
            )
            csv_file.flush()

            if metrics["accuracy"] > best_acc:
                best_acc = metrics["accuracy"]
                best_epoch = epoch
                best_metrics = metrics
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "metrics": metrics,
                        "metadata": dict(metadata),
                    },
                    run_dir / "best.pt",
                )

    # Reload best checkpoint to export ROC curves alongside final metrics
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    final_metrics = evaluate(model, test_loader, device, num_classes, include_roc=True)
    roc_curves = final_metrics.pop("roc_curves", {})

    (run_dir / "roc_curves.json").write_text(json.dumps(roc_curves, separators=(",", ":")))
    fold_summary = {
        **dict(metadata),
        "best_epoch": best_epoch,
        "metrics": final_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(fold_summary, indent=2))
    return fold_summary
