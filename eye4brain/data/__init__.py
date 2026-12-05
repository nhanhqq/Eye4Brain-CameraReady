"""Dataset loading, domain normalization, and CV splitting utilities for Eye4Brain."""

from .dataset import (
    Eye4BrainDataset,
    TensorBatchLoader,
    TensorStore,
    fit_train_normalization,
    load_cached_dataset,
    normalize_domains,
)
from .splits import (
    FoldSplit,
    build_fold_split,
    leave_one_subject_out_split,
    split_target_by_trial,
    subject_dependent_trial_split,
)

__all__ = [
    "Eye4BrainDataset",
    "TensorStore",
    "TensorBatchLoader",
    "load_cached_dataset",
    "normalize_domains",
    "fit_train_normalization",
    "FoldSplit",
    "build_fold_split",
    "leave_one_subject_out_split",
    "split_target_by_trial",
    "subject_dependent_trial_split",
]
