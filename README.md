# Eye4Brain: Hybrid Quantum–Classical Multimodal EEG and Eye-Movement Emotion Recognition

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-12263F.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-2563EB.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)

Official camera-ready implementation of **Eye4Brain**, a lightweight (~0.23M parameters) hybrid quantum–classical architecture for multimodal EEG and eye-movement emotion recognition on **SEED-IV** and **SEED-V**.

---

## Overview

Human affective states manifest jointly across cortical electrophysiology (EEG) and autonomic/behavioral oculomotor dynamics (pupil, gaze, fixation, saccade, and blink), yet the two modalities exhibit heterogeneous feature geometries, temporal asynchrony, and subject-dependent reliability shifts. **Eye4Brain** addresses these challenges through three tightly coupled stages:

1. **Modality-Specific Encoding & Lag-Aware Alignment** — A 62-electrode **Spatial Graph Encoder** (blending an anatomical 8-region prior with learned per-window dynamic edges; fused with spectrogram and functional connectivity views on SEED-IV) and a five-group **Semantic Eye Encoder** (with amplitude and joint raw-feature residuals), aligned via **Bidirectional Lag-Aware Cross-Modal Attention** across offsets $\{-1, 0, +1\}$ and aggregated by a shared **Temporal Mixer** with masked attention pooling.
2. **Hybrid Quantum–Classical Joint Expert** — Compresses 24D modality tokens into 8D for exact differentiable **4-qubit Quantum Q/K Cross-Attention**, followed by classical multi-head cross-attention, **Shared–Private Decomposition**, residual token/raw/channel pathways, an **Adaptive 4-Qubit Quantum Interaction Residual** gated by classical predictive entropy and cross-modal disagreement, and a **Statistical Mean/SD Logit Branch**. The entire quantum subsystem requires only **48 trainable rotation parameters** (three 4-qubit, depth-2 circuits) simulated exactly via a batched PyTorch state-vector backend.
3. **Reliability-Gated Multimodal Expert Fusion** — Combines independent **EEG-only** and **Eye-only** unimodal experts with the **Joint Multimodal Expert** using a learned **Class-wise Softmax Gate** conditioned on pooled modality embeddings, eye-availability ratio, and expert predictive entropies.

<p align="center">
  <img src="assets/architecture.png" alt="Eye4Brain Architecture" width="100%"/>
</p>

---

## Main Benchmark Results

All evaluations follow strict multi-seed cross-validation (**seeds 7 and 42**, 150 epochs). Metrics are averaged across seeds within each subject first, then reported as **Mean ± SD** ($N-1$ degrees of freedom) across all subjects (15 subjects on SEED-IV; 16 subjects on SEED-V).

| Dataset | Protocol | Subjects | Accuracy (%) | Balanced Acc (%) | Macro-F1 (%) | Weighted F1 (%) | Cohen's $\kappa$ | MCC | Macro OVR AUC (%) | Params (Total / Quantum) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SEED-IV** (4 classes) | Cross-Subject (LOSO) | 15 | **84.39 ± 4.63** | 84.44 ± 4.55 | **84.30 ± 4.61** | 84.31 ± 4.66 | 0.79 ± 0.06 | 0.79 ± 0.06 | **95.49 ± 2.09** | 228,880 / 48 |
| **SEED-IV** (4 classes) | Subject-Dependent | 15 | **89.51 ± 5.00** | 89.58 ± 4.95 | **89.44 ± 4.99** | 89.48 ± 5.00 | 0.86 ± 0.07 | 0.86 ± 0.07 | **96.96 ± 2.03** | 228,880 / 48 |
| **SEED-V** (5 classes) | Cross-Subject (LOSO) | 16 | **85.85 ± 6.95** | 85.37 ± 7.34 | **85.21 ± 7.45** | 85.61 ± 7.10 | 0.82 ± 0.09 | 0.83 ± 0.09 | **96.38 ± 3.49** | 229,773 / 48 |
| **SEED-V** (5 classes) | Subject-Dependent | 16 | **88.64 ± 7.34** | 88.18 ± 7.74 | **87.95 ± 7.98** | 88.31 ± 7.74 | 0.86 ± 0.09 | 0.86 ± 0.09 | **97.30 ± 2.92** | 229,773 / 48 |

> Full per-class precision/recall/F1/AUC tables and all 124 per-subject runs are provided in [docs/RESULTS.md](docs/RESULTS.md) and [results/](results/).

### Aggregated Confusion Matrices

<p align="center">
  <img src="assets/figures/confusion_matrices_2x2.png" alt="Eye4Brain Confusion Matrices on SEED-IV and SEED-V" width="100%"/>
</p>

Individual vector PDF and 300-DPI PNG panels are stored in [`assets/figures/`](assets/figures/) for direct inclusion in LaTeX manuscripts:
- [`cm_seed_iv_cross_subject.pdf`](assets/figures/cm_seed_iv_cross_subject.pdf) / [`.png`](assets/figures/cm_seed_iv_cross_subject.png)
- [`cm_seed_iv_subject_dependent.pdf`](assets/figures/cm_seed_iv_subject_dependent.pdf) / [`.png`](assets/figures/cm_seed_iv_subject_dependent.png)
- [`cm_seed_v_cross_subject.pdf`](assets/figures/cm_seed_v_cross_subject.pdf) / [`.png`](assets/figures/cm_seed_v_cross_subject.png)
- [`cm_seed_v_subject_dependent.pdf`](assets/figures/cm_seed_v_subject_dependent.pdf) / [`.png`](assets/figures/cm_seed_v_subject_dependent.png)

### Per-Subject Accuracy Breakdown

<p align="center">
  <img src="assets/figures/per_subject_accuracy.png" alt="Eye4Brain Per-Subject Accuracy" width="100%"/>
</p>

---

## Leave-One-Component-Out Ablation Study

Every architectural module (**P01–P14**) and unimodal control (**P15–P16**) was evaluated under the **exact same full 150-epoch protocol, cross-validation folds, disjoint trial splits, hyperparameters, and random seeds (7 and 42)** as **Full Eye4Brain (P00)** (1,984 total ablation runs across all 4 benchmarks).

<p align="center">
  <img src="assets/figures/ablation_summary.png" alt="Eye4Brain Leave-One-Component-Out Ablation Impact" width="100%"/>
</p>

| ID | Variant | SEED-IV CS Acc (%) | SEED-IV SD Acc (%) | SEED-V CS Acc (%) | SEED-V SD Acc (%) | Mean $\Delta$Acc vs P00 (pp) |
|---|---|---:|---:|---:|---:|---:|
| **P00** | **Full Eye4Brain** | **84.39 ± 4.63** | **89.51 ± 5.00** | **85.85 ± 6.95** | **88.64 ± 7.34** | **—** |
| P01 | w/o EEG Spatial Graph | 83.19 ± 4.31 | 87.67 ± 5.01 | 82.56 ± 6.83 | 84.76 ± 7.19 | +2.55 |
| P02 | w/o Eye Group Encoder | 83.52 ± 4.13 | 87.89 ± 4.55 | 82.90 ± 7.94 | 84.91 ± 8.21 | +2.30 |
| P03 | w/o Temporal Alignment | 82.88 ± 4.43 | 88.00 ± 4.21 | 82.14 ± 7.31 | 84.90 ± 8.08 | +2.62 |
| P04 | w/o Temporal Mixer | 82.71 ± 4.66 | 87.58 ± 4.67 | 82.57 ± 8.54 | 85.07 ± 9.33 | +2.62 |
| P05 | w/o Quantum Q/K | 83.14 ± 4.41 | 87.93 ± 4.31 | 82.81 ± 7.18 | 84.40 ± 8.86 | +2.53 |
| P06 | w/o Classical Cross-Attention | 82.59 ± 4.56 | 87.74 ± 4.36 | 83.40 ± 8.67 | 84.36 ± 9.29 | +2.58 |
| P07 | w/o Quantum Residual | 82.98 ± 3.84 | 87.26 ± 5.00 | 81.85 ± 7.73 | 84.20 ± 8.95 | +3.03 |
| P08 | w/o Shared/Private | 82.71 ± 4.13 | 86.97 ± 4.38 | 81.78 ± 7.54 | 84.08 ± 9.17 | +3.21 |
| P09 | w/o Token Fusion | 82.90 ± 4.57 | 87.77 ± 5.41 | 81.26 ± 7.86 | 84.67 ± 8.66 | +2.95 |
| P10 | w/o Raw Fusion | 83.89 ± 5.06 | 87.65 ± 5.52 | 83.50 ± 9.67 | 84.97 ± 9.13 | +2.10 |
| P11 | w/o Channel Residual | 83.18 ± 4.60 | 87.36 ± 5.11 | 82.67 ± 7.68 | 85.13 ± 7.96 | +2.52 |
| P12 | w/o Statistical Fusion | 83.16 ± 4.82 | 87.92 ± 5.37 | 82.37 ± 7.63 | 85.05 ± 7.59 | +2.47 |
| P13 | w/o Expert Fusion | 83.02 ± 4.37 | 87.35 ± 5.47 | 81.91 ± 7.42 | 84.94 ± 8.22 | +2.79 |
| P14 | w/o Class-wise Gate | 83.11 ± 4.48 | 87.49 ± 5.26 | 82.04 ± 7.86 | 84.04 ± 8.58 | +2.93 |
| P15 | w/o EEG (Eye-only) | 75.86 ± 7.30 | 79.08 ± 7.06 | 77.69 ± 10.09 | 80.11 ± 9.79 | +8.91 |
| P16 | w/o Eye (EEG-only) | 69.73 ± 9.01 | 76.21 ± 10.14 | 64.13 ± 11.70 | 69.60 ± 11.28 | +17.18 |

> Complete accuracy, Macro-F1, Balanced Accuracy, and paired bootstrap 95% CI tables are available in [docs/ABLATION.md](docs/ABLATION.md).

---

## Hyperparameters

All hyperparameters are declaratively specified in [`configs/seed_iv.yaml`](configs/seed_iv.yaml) and [`configs/seed_v.yaml`](configs/seed_v.yaml):

| Hyperparameter | SEED-IV | SEED-V |
|---|---|---|
| EEG Input Views | DE + Spectrogram + Connectivity | DE (62 × 5) |
| Eye Feature Groups (Total Dim) | 5 groups (31) | 5 groups (33) |
| Sequence Length ($T$) | 8 consecutive 4-s windows | 8 consecutive 4-s windows |
| Representation Dim ($D$) | 24 | 24 |
| Quantum Circuit Topology | 4 qubits, depth 2 (3 PQCs, 48 params) | 4 qubits, depth 2 (3 PQCs, 48 params) |
| Token / Raw / Channel / Stat Hidden | 64 / 64 / 16 ($\alpha_0{=}0.1$) / 128 | 64 / 64 / 16 ($\alpha_0{=}0.1$) / 128 |
| Dropout | 0.6 | 0.5 |
| Mixup $\alpha$ | 0.4 | 0.2 |
| Label Smoothing | 0.05 | 0.0 |
| Aux Loss Weights (Expert / Classical) | 0.2 / 0.1 | 0.2 / 0.1 |
| Optimizer | AdamW (weight decay = 0.01) | AdamW (weight decay = 0.01) |
| Learning Rate (Classical / Quantum) | $1\times10^{-3}$ / $3\times10^{-4}$ | $1\times10^{-3}$ / $3\times10^{-4}$ |
| LR Schedule | 10-epoch linear warmup + cosine (150 epochs) | 10-epoch linear warmup + cosine (150 epochs) |
| Batch Size / Gradient Clip | 256 / 5.0 | 256 / 5.0 |
| Normalization | Label-free `(subject, session)` + source-only pooled-time | Label-free `(subject, session)` + source-only pooled-time |
| Random Seeds | 7, 42 | 7, 42 |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/<your-username>/Eye4Brain.git
cd Eye4Brain
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation

Obtain the official **SEED-IV** and **SEED-V** datasets from the [BCMI Laboratory (SJTU)](https://bcmi.sjtu.edu.cn/home/seed/), then build the canonical contiguous 8-window `.npz` caches:

```bash
# SEED-IV (15 subjects, 4 classes)
python -m eye4brain.data.preprocess.build_seed_iv \
  --root data/raw/seed_iv \
  --out data/cache/seediv_contiguous_t8.npz

# SEED-V (16 subjects, 5 classes)
python -m eye4brain.data.preprocess.build_seed_v \
  --root data/raw/seed_v \
  --out data/cache/seedv_de_eye_t8.npz
```

### 3. Cross-Validation Training & Evaluation

Run full Leave-One-Subject-Out (Cross-Subject) or Subject-Dependent Cross-Validation with a single command:

```bash
# SEED-IV — Cross-Subject LOSO (15 folds × seeds 7, 42)
python train.py --config configs/seed_iv.yaml --protocol cross_subject

# SEED-IV — Subject-Dependent (50% disjoint target trials)
python train.py --config configs/seed_iv.yaml --protocol subject_dependent

# SEED-V — Cross-Subject LOSO (16 folds × seeds 7, 42)
python train.py --config configs/seed_v.yaml --protocol cross_subject

# SEED-V — Subject-Dependent (50% disjoint target trials)
python train.py --config configs/seed_v.yaml --protocol subject_dependent
```

Run any ablation variant (`P01`–`P16`) or override hyperparameters directly from CLI:

```bash
# Example: Run P05 (w/o Quantum Q/K) on SEED-IV Cross-Subject
python train.py --config configs/seed_iv.yaml --protocol cross_subject --variant P05

# Example: Run a single fold with custom hyperparameters
python train.py --config configs/seed_iv.yaml --fold 0 --seeds 7 --epochs 150 --lr 1e-3 --quantum-lr 3e-4 --dropout 0.6
```

### 4. Re-Render Figures & Run Unit Tests

```bash
# Re-generate all vector PDF and 300-DPI PNG figures from results/
python scripts/render_figures.py --results-dir results --out-dir assets/figures --dpi 300

# Verify model forward/backward, quantum simulator, all 16 ablations, and CV splitters
pytest -q
```

---

## Repository Structure

```text
Eye4Brain_camera_ready/
├── train.py                          # Single clean entry point for Cross-Validation (CS & SD)
├── configs/
│   ├── seed_iv.yaml                  # SEED-IV hyperparameters
│   ├── seed_v.yaml                   # SEED-V hyperparameters
│   └── ablations.yaml                # Declarative definitions for P00–P16 ablation catalog
├── eye4brain/
│   ├── models/
│   │   ├── eye4brain.py              # Core Eye4Brain multimodal architecture
│   │   ├── eeg_encoder.py            # SpatialGraphEncoder + DE/Spec/Conn multi-view encoders
│   │   ├── eye_encoder.py            # 5-group semantic EyeMultiViewEncoder
│   │   ├── temporal.py               # LagAwareCrossAttention + TinyTemporalMixer
│   │   ├── quantum.py                # Exact batched 4-qubit PQC + QuantumCrossAttention + QuantumGate
│   │   ├── fusion.py                 # Classical cross-attention, shared-private, raw/channel/stat branches
│   │   └── unimodal.py               # True unimodal controls (P15 Eye-only, P16 EEG-only)
│   ├── data/
│   │   ├── dataset.py                # Cache loading, domain normalization, PyTorch Dataset & TensorStore
│   │   ├── splits.py                 # LOSO & class-balanced disjoint-trial CV splitters
│   │   └── preprocess/               # Official SEED-IV & SEED-V preprocessing scripts
│   └── training/
│       ├── trainer.py                # Clean training loop, optimizer/scheduler, checkpointing
│       ├── mixup.py                  # Mask-aware multimodal Mixup
│       └── metrics.py                # Complete multiclass metrics, OVR ROC-AUC & CV aggregation
├── scripts/
│   ├── export_results.py             # Parse raw reports into structured JSON/CSV tables
│   └── render_figures.py             # Vector PDF + 300-DPI PNG confusion matrices & analysis plots
├── results/                          # Verified summary JSONs and CSVs (main, per-subject, ablation)
├── assets/                           # Architecture diagram and rendered publication figures
├── docs/                             # Detailed experimental report (RESULTS.md) & ablation study (ABLATION.md)
└── tests/                            # Unit tests for architecture, quantum circuits, ablations, and CV splits
```

---

## Evaluation Protocols

- **Cross-Subject (LOSO)**: In fold $k$, the model trains on all $N-1$ source subjects and evaluates on the held-out target subject $k$.
- **Subject-Dependent (Disjoint Trial-Group Split)**: In fold $k$, the target subject's complete `(session, trial)` groups are partitioned into a class-balanced 50% / 50% split with zero trial overlap; the model trains on $N-1$ source subjects plus the target training trials and evaluates strictly on the unseen target trials.
- **Normalization**: Label-free per-`(subject, session)` z-score standardization removes inter-subject and inter-session scale shifts without accessing target labels, followed by pooled-time standardization fitted strictly on source training subjects.

---

## Citation

If you find **Eye4Brain** useful in your research, please cite:

```bibtex
@article{eye4brain2026,
  title   = {Eye4Brain: Hybrid Quantum--Classical Multimodal EEG and Eye-Movement Emotion Recognition},
  author  = {Authors},
  journal = {Journal Name},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
