"""Training loop, Mixup augmentation, and evaluation metrics for Eye4Brain."""

from .metrics import aggregate_subject_metrics, classification_metrics
from .mixup import mixup_batch
from .trainer import build_optimizer_and_scheduler, evaluate, train_fold

__all__ = [
    "mixup_batch",
    "classification_metrics",
    "aggregate_subject_metrics",
    "build_optimizer_and_scheduler",
    "evaluate",
    "train_fold",
]
