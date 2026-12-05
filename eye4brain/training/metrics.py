"""Multiclass evaluation metrics and subject-level cross-validation aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor


def classification_metrics(
    logits: Tensor,
    labels: Tensor,
    num_classes: int,
    include_roc: bool = False,
) -> dict[str, Any]:
    """Compute multiclass accuracy, balanced accuracy, precision/recall/F1, kappa, MCC, OVR AUC, and CM."""
    pred = logits.argmax(dim=-1).long()
    labels = labels.long()
    cm = torch.bincount(labels * num_classes + pred, minlength=num_classes**2)
    cm = cm.reshape(num_classes, num_classes).to(torch.float64)

    support = cm.sum(dim=1)
    predicted = cm.sum(dim=0)
    tp = cm.diag()

    precision = tp / predicted.clamp_min(1.0)
    recall = tp / support.clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)

    total = support.sum().clamp_min(1.0)
    accuracy = tp.sum() / total
    expected = (support * predicted).sum() / total.square()
    kappa = (accuracy - expected) / (1.0 - expected).clamp_min(1e-12)

    numerator = tp.sum() * total - (support * predicted).sum()
    denominator = (
        (total.square() - predicted.square().sum()) * (total.square() - support.square().sum())
    ).clamp_min(0.0).sqrt()
    mcc = numerator / denominator.clamp_min(1e-12)

    probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()
    truth = labels.detach().cpu().numpy()

    per_class_auc: dict[str, float | None] = {}
    roc_curves: dict[str, dict[str, Any] | None] = {}
    auc_values: list[float] = []
    auc_weights: list[int] = []

    for cid in range(num_classes):
        binary = (truth == cid).astype(np.int8)
        positives = int(binary.sum())
        negatives = int(len(binary) - positives)
        if positives == 0 or negatives == 0:
            per_class_auc[str(cid)] = None
            if include_roc:
                roc_curves[str(cid)] = None
            continue

        scores = probs[:, cid]
        order = np.argsort(-scores, kind="mergesort")
        sorted_scores = scores[order]
        sorted_binary = binary[order]
        distinct = np.flatnonzero(np.diff(sorted_scores))
        thresh_idx = np.r_[distinct, len(sorted_scores) - 1]
        tp_curve = np.cumsum(sorted_binary)[thresh_idx]
        fp_curve = thresh_idx + 1 - tp_curve

        tpr = np.r_[0.0, tp_curve / positives]
        fpr = np.r_[0.0, fp_curve / negatives]
        auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
        per_class_auc[str(cid)] = auc
        auc_values.append(auc)
        auc_weights.append(positives)
        if include_roc:
            thresholds = np.r_[np.inf, sorted_scores[thresh_idx]]
            roc_curves[str(cid)] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": [None if np.isinf(v) else float(v) for v in thresholds],
            }

    result: dict[str, Any] = {
        "accuracy": float(accuracy.item()),
        "balanced_accuracy": float(recall.mean().item()),
        "macro_precision": float(precision.mean().item()),
        "macro_recall": float(recall.mean().item()),
        "macro_f1": float(f1.mean().item()),
        "weighted_f1": float((f1 * support).sum().div(total).item()),
        "cohen_kappa": float(kappa.item()),
        "matthews_corrcoef": float(mcc.item()),
        "roc_auc_macro_ovr": float(np.mean(auc_values)) if auc_values else None,
        "roc_auc_weighted_ovr": float(np.average(auc_values, weights=auc_weights)) if auc_values else None,
        "n_samples": int(total.item()),
        "class_support": support.to(torch.int64).tolist(),
        "per_class": {
            str(i): {
                "precision": float(precision[i].item()),
                "recall": float(recall[i].item()),
                "f1": float(f1[i].item()),
                "support": int(support[i].item()),
                "roc_auc_ovr": per_class_auc[str(i)],
            }
            for i in range(num_classes)
        },
        "confusion_matrix": cm.to(torch.int64).tolist(),
    }
    if include_roc:
        result["roc_curves"] = roc_curves
    return result


SUMMARY_KEYS: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "cohen_kappa",
    "matthews_corrcoef",
    "roc_auc_macro_ovr",
    "roc_auc_weighted_ovr",
)


def aggregate_subject_metrics(fold_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Average repeated seeds within each subject first, then compute mean +/- SD across subjects."""
    by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pooled_cm: np.ndarray | None = None

    for rec in fold_records:
        by_subject[int(rec["target_subject"])].append(rec["metrics"])
        cm = np.asarray(rec["metrics"]["confusion_matrix"], dtype=np.int64)
        pooled_cm = cm.copy() if pooled_cm is None else pooled_cm + cm

    summary: dict[str, dict[str, float]] = {}
    for key in SUMMARY_KEYS:
        subject_means = []
        for runs in by_subject.values():
            vals = [float(m[key]) for m in runs if m.get(key) is not None]
            if vals:
                subject_means.append(float(np.mean(vals)))
        if subject_means:
            arr = np.asarray(subject_means, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            summary[key] = {"mean": float(np.mean(arr)), "sd": sd}

    return {
        "num_subjects": len(by_subject),
        "num_runs": len(fold_records),
        "metrics": summary,
        "pooled_confusion_matrix": pooled_cm.tolist() if pooled_cm is not None else [],
    }
