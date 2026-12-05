# Eye4Brain — Leave-One-Component-Out Ablation Study

**Protocol:** All 17 configurations — **Full Eye4Brain (P00)**, 14 architectural ablations (**P01–P14**), and 2 true single-modality controls (**P15–P16**) — were trained and evaluated under the **identical full 150-epoch training schedule, cross-validation folds, disjoint trial splits, hyperparameters, and random seeds (7 and 42)** across all four benchmarks (1,984 total ablation runs).

Metrics average seeds 7 and 42 within each subject before computing cross-subject **Mean ± SD** ($N-1$ degrees of freedom). Paired deltas ($\Delta = \text{P00} - \text{Ablation}$, in percentage points; positive values indicate accuracy/F1 lost when removing the component) report subject-level differences with **10,000-resample bootstrap 95% confidence intervals**.

![Eye4Brain Ablation Impact](../assets/figures/ablation_summary.png)

## 1. Component Catalog

| ID | Variant | Specification |
|---|---|---|
| P00 | Full Eye4Brain | Complete Eye4Brain architecture (all multimodal, temporal, quantum, and expert pathways) |
| P01 | w/o EEG Spatial Graph | Fixed regional pooling; all other pathways retained |
| P02 | w/o Eye Group Encoder | One flat Eye projector replicated into five token slots; amplitude/raw residuals retained |
| P03 | w/o Temporal Alignment | Skip lag alignment |
| P04 | w/o Temporal Mixer | Masked temporal mean |
| P05 | w/o Quantum Q/K | Skip Q/K circuit and compression/expansion; classical attention retained |
| P06 | w/o Classical Cross-Attention | Quantum token interaction retained |
| P07 | w/o Quantum Residual | Classical latent forwarded directly to final head |
| P08 | w/o Shared/Private | Concat EEG/Eye means -> 48-to-16 MLP; quantum residual retained |
| P09 | w/o Token Fusion | No flattened-token latent bypass |
| P10 | w/o Raw Fusion | Disable both separate and fallback raw fusion |
| P11 | w/o Channel Residual | No EEG channel bypass |
| P12 | w/o Statistical Fusion | No mean/std logits bypass |
| P13 | w/o Expert Fusion | Multimodal classifier only; expert auxiliary weight zero |
| P14 | w/o Class-wise Gate | Uniform mean over valid experts; expert supervision retained |
| P15 | w/o EEG (Eye-only) | True Eye-only encoder, temporal, raw/statistical and classifier paths |
| P16 | w/o Eye (EEG-only) | True EEG-only encoder, temporal, channel/raw/statistical and classifier paths |

## 2. Benchmark Results by Dataset and Protocol

### SEED-IV — Cross-Subject (LOSO)

| ID | Variant | Acc (%) | Macro-F1 (%) | Balanced Acc (%) | Paired Δ Acc vs P00 (95% CI, pp) | Paired Δ Macro-F1 vs P00 (95% CI, pp) |
|---|---|---:|---:|---:|---:|---:|
| **P00** | **Full Eye4Brain** | **84.39 ± 4.63** | **84.30 ± 4.61** | 84.44 ± 4.55 | — | — |
| P01 | w/o EEG Spatial Graph | 83.19 ± 4.31 | 83.05 ± 4.31 | 83.12 ± 4.34 | +1.20 [+0.52, +1.88] | +1.26 [+0.57, +1.93] |
| P02 | w/o Eye Group Encoder | 83.52 ± 4.13 | 83.39 ± 4.14 | 83.47 ± 4.17 | +0.87 [-0.01, +1.77] | +0.91 [-0.01, +1.84] |
| P03 | w/o Temporal Alignment | 82.88 ± 4.43 | 82.77 ± 4.43 | 82.90 ± 4.45 | +1.51 [+0.83, +2.25] | +1.53 [+0.84, +2.27] |
| P04 | w/o Temporal Mixer | 82.71 ± 4.66 | 82.59 ± 4.72 | 82.69 ± 4.73 | +1.68 [+0.77, +2.72] | +1.71 [+0.75, +2.81] |
| P05 | w/o Quantum Q/K | 83.14 ± 4.41 | 83.03 ± 4.44 | 83.16 ± 4.52 | +1.25 [+0.28, +2.23] | +1.27 [+0.31, +2.26] |
| P06 | w/o Classical Cross-Attention | 82.59 ± 4.56 | 82.40 ± 4.64 | 82.49 ± 4.66 | +1.80 [+0.80, +2.87] | +1.91 [+0.87, +3.06] |
| P07 | w/o Quantum Residual | 82.98 ± 3.84 | 82.80 ± 3.94 | 82.92 ± 4.00 | +1.41 [-0.10, +2.85] | +1.50 [-0.02, +3.00] |
| P08 | w/o Shared/Private | 82.71 ± 4.13 | 82.52 ± 4.23 | 82.66 ± 4.33 | +1.68 [+0.59, +2.82] | +1.79 [+0.64, +2.96] |
| P09 | w/o Token Fusion | 82.90 ± 4.57 | 82.70 ± 4.62 | 82.90 ± 4.58 | +1.49 [+0.41, +2.78] | +1.61 [+0.48, +2.97] |
| P10 | w/o Raw Fusion | 83.89 ± 5.06 | 83.74 ± 5.02 | 84.03 ± 4.83 | +0.50 [-0.47, +1.55] | +0.56 [-0.41, +1.62] |
| P11 | w/o Channel Residual | 83.18 ± 4.60 | 83.04 ± 4.64 | 83.21 ± 4.60 | +1.21 [+0.51, +1.94] | +1.26 [+0.52, +2.05] |
| P12 | w/o Statistical Fusion | 83.16 ± 4.82 | 83.04 ± 4.83 | 83.17 ± 4.82 | +1.23 [+0.54, +1.93] | +1.27 [+0.56, +2.00] |
| P13 | w/o Expert Fusion | 83.02 ± 4.37 | 82.92 ± 4.37 | 83.03 ± 4.31 | +1.37 [+0.78, +2.03] | +1.38 [+0.78, +2.06] |
| P14 | w/o Class-wise Gate | 83.11 ± 4.48 | 82.89 ± 4.53 | 83.00 ± 4.54 | +1.28 [+0.55, +1.99] | +1.42 [+0.63, +2.20] |
| P15 | w/o EEG (Eye-only) | 75.86 ± 7.30 | 75.86 ± 6.98 | 76.16 ± 7.06 | +8.53 [+5.80, +11.59] | +8.44 [+5.75, +11.37] |
| P16 | w/o Eye (EEG-only) | 69.73 ± 9.01 | 69.34 ± 9.11 | 69.51 ± 9.23 | +14.66 [+11.24, +17.85] | +14.96 [+11.46, +18.22] |

### SEED-IV — Subject-Dependent

| ID | Variant | Acc (%) | Macro-F1 (%) | Balanced Acc (%) | Paired Δ Acc vs P00 (95% CI, pp) | Paired Δ Macro-F1 vs P00 (95% CI, pp) |
|---|---|---:|---:|---:|---:|---:|
| **P00** | **Full Eye4Brain** | **89.51 ± 5.00** | **89.44 ± 4.99** | 89.58 ± 4.95 | — | — |
| P01 | w/o EEG Spatial Graph | 87.67 ± 5.01 | 87.54 ± 5.00 | 87.75 ± 5.07 | +1.85 [+1.31, +2.37] | +1.90 [+1.34, +2.43] |
| P02 | w/o Eye Group Encoder | 87.89 ± 4.55 | 87.76 ± 4.59 | 87.85 ± 4.66 | +1.63 [+0.64, +2.52] | +1.68 [+0.73, +2.54] |
| P03 | w/o Temporal Alignment | 88.00 ± 4.21 | 87.84 ± 4.23 | 87.99 ± 4.24 | +1.51 [+0.60, +2.69] | +1.61 [+0.65, +2.81] |
| P04 | w/o Temporal Mixer | 87.58 ± 4.67 | 87.43 ± 4.73 | 87.57 ± 4.74 | +1.94 [+0.89, +3.10] | +2.01 [+0.94, +3.18] |
| P05 | w/o Quantum Q/K | 87.93 ± 4.31 | 87.85 ± 4.29 | 87.96 ± 4.35 | +1.58 [+0.79, +2.29] | +1.59 [+0.80, +2.31] |
| P06 | w/o Classical Cross-Attention | 87.74 ± 4.36 | 87.53 ± 4.45 | 87.72 ± 4.34 | +1.77 [+0.83, +2.74] | +1.91 [+0.97, +2.88] |
| P07 | w/o Quantum Residual | 87.26 ± 5.00 | 87.10 ± 5.01 | 87.27 ± 4.93 | +2.25 [+0.97, +3.66] | +2.34 [+1.02, +3.77] |
| P08 | w/o Shared/Private | 86.97 ± 4.38 | 86.81 ± 4.46 | 87.00 ± 4.52 | +2.54 [+1.74, +3.39] | +2.63 [+1.84, +3.46] |
| P09 | w/o Token Fusion | 87.77 ± 5.41 | 87.64 ± 5.44 | 87.80 ± 5.37 | +1.75 [+0.75, +2.97] | +1.80 [+0.75, +3.09] |
| P10 | w/o Raw Fusion | 87.65 ± 5.52 | 87.53 ± 5.48 | 87.70 ± 5.48 | +1.87 [+1.09, +2.77] | +1.91 [+1.11, +2.81] |
| P11 | w/o Channel Residual | 87.36 ± 5.11 | 87.23 ± 5.08 | 87.45 ± 5.09 | +2.16 [+1.40, +2.95] | +2.21 [+1.40, +3.02] |
| P12 | w/o Statistical Fusion | 87.92 ± 5.37 | 87.78 ± 5.38 | 87.88 ± 5.33 | +1.60 [+1.13, +2.08] | +1.66 [+1.19, +2.14] |
| P13 | w/o Expert Fusion | 87.35 ± 5.47 | 87.21 ± 5.58 | 87.27 ± 5.63 | +2.17 [+1.37, +3.02] | +2.23 [+1.41, +3.14] |
| P14 | w/o Class-wise Gate | 87.49 ± 5.26 | 87.38 ± 5.26 | 87.54 ± 5.25 | +2.02 [+1.09, +3.06] | +2.06 [+1.13, +3.08] |
| P15 | w/o EEG (Eye-only) | 79.08 ± 7.06 | 78.82 ± 7.13 | 79.30 ± 7.16 | +10.43 [+7.89, +13.25] | +10.62 [+8.01, +13.53] |
| P16 | w/o Eye (EEG-only) | 76.21 ± 10.14 | 75.66 ± 10.34 | 75.87 ± 10.25 | +13.30 [+9.97, +16.77] | +13.78 [+10.31, +17.39] |

### SEED-V — Cross-Subject (LOSO)

| ID | Variant | Acc (%) | Macro-F1 (%) | Balanced Acc (%) | Paired Δ Acc vs P00 (95% CI, pp) | Paired Δ Macro-F1 vs P00 (95% CI, pp) |
|---|---|---:|---:|---:|---:|---:|
| **P00** | **Full Eye4Brain** | **85.85 ± 6.95** | **85.21 ± 7.45** | 85.37 ± 7.34 | — | — |
| P01 | w/o EEG Spatial Graph | 82.56 ± 6.83 | 82.07 ± 7.06 | 82.41 ± 6.94 | +3.29 [+1.68, +4.98] | +3.14 [+1.36, +5.07] |
| P02 | w/o Eye Group Encoder | 82.90 ± 7.94 | 82.35 ± 8.30 | 82.65 ± 8.17 | +2.95 [+1.38, +4.51] | +2.85 [+1.23, +4.55] |
| P03 | w/o Temporal Alignment | 82.14 ± 7.31 | 81.60 ± 7.43 | 81.94 ± 7.38 | +3.71 [+2.40, +5.08] | +3.60 [+2.21, +5.01] |
| P04 | w/o Temporal Mixer | 82.57 ± 8.54 | 82.15 ± 8.74 | 82.36 ± 8.72 | +3.28 [+1.58, +4.95] | +3.06 [+1.44, +4.69] |
| P05 | w/o Quantum Q/K | 82.81 ± 7.18 | 82.33 ± 7.28 | 82.66 ± 7.19 | +3.04 [+1.84, +4.18] | +2.87 [+1.72, +4.03] |
| P06 | w/o Classical Cross-Attention | 83.40 ± 8.67 | 82.81 ± 8.96 | 83.00 ± 9.00 | +2.45 [+0.70, +4.20] | +2.40 [+0.77, +4.04] |
| P07 | w/o Quantum Residual | 81.85 ± 7.73 | 81.23 ± 8.30 | 81.68 ± 8.20 | +4.00 [+2.54, +5.49] | +3.97 [+2.36, +5.60] |
| P08 | w/o Shared/Private | 81.78 ± 7.54 | 81.53 ± 7.42 | 81.83 ± 7.53 | +4.07 [+2.40, +5.58] | +3.68 [+2.13, +5.11] |
| P09 | w/o Token Fusion | 81.26 ± 7.86 | 80.81 ± 8.18 | 81.10 ± 8.10 | +4.59 [+3.30, +5.95] | +4.40 [+3.11, +5.80] |
| P10 | w/o Raw Fusion | 83.50 ± 9.67 | 82.90 ± 10.16 | 83.16 ± 10.03 | +2.35 [+0.33, +4.45] | +2.30 [+0.31, +4.37] |
| P11 | w/o Channel Residual | 82.67 ± 7.68 | 82.10 ± 7.95 | 82.33 ± 7.92 | +3.18 [+2.10, +4.20] | +3.11 [+2.02, +4.14] |
| P12 | w/o Statistical Fusion | 82.37 ± 7.63 | 82.04 ± 7.53 | 82.08 ± 7.92 | +3.48 [+1.94, +5.12] | +3.17 [+1.70, +4.73] |
| P13 | w/o Expert Fusion | 81.91 ± 7.42 | 81.32 ± 7.80 | 81.67 ± 7.54 | +3.94 [+2.59, +5.37] | +3.89 [+2.46, +5.47] |
| P14 | w/o Class-wise Gate | 82.04 ± 7.86 | 81.38 ± 8.21 | 81.69 ± 8.07 | +3.81 [+2.31, +5.46] | +3.82 [+2.15, +5.69] |
| P15 | w/o EEG (Eye-only) | 77.69 ± 10.09 | 77.18 ± 9.90 | 77.44 ± 10.00 | +8.16 [+5.34, +11.28] | +8.03 [+5.33, +11.03] |
| P16 | w/o Eye (EEG-only) | 64.13 ± 11.70 | 63.19 ± 11.75 | 64.06 ± 11.90 | +21.72 [+18.00, +25.77] | +22.02 [+18.14, +26.24] |

### SEED-V — Subject-Dependent

| ID | Variant | Acc (%) | Macro-F1 (%) | Balanced Acc (%) | Paired Δ Acc vs P00 (95% CI, pp) | Paired Δ Macro-F1 vs P00 (95% CI, pp) |
|---|---|---:|---:|---:|---:|---:|
| **P00** | **Full Eye4Brain** | **88.64 ± 7.34** | **87.95 ± 7.98** | 88.18 ± 7.74 | — | — |
| P01 | w/o EEG Spatial Graph | 84.76 ± 7.19 | 84.16 ± 7.42 | 84.74 ± 7.54 | +3.87 [+2.45, +5.32] | +3.80 [+2.18, +5.45] |
| P02 | w/o Eye Group Encoder | 84.91 ± 8.21 | 84.34 ± 8.44 | 84.41 ± 8.40 | +3.73 [+2.37, +5.12] | +3.61 [+2.20, +5.11] |
| P03 | w/o Temporal Alignment | 84.90 ± 8.08 | 84.34 ± 8.33 | 84.76 ± 8.10 | +3.74 [+2.08, +5.48] | +3.62 [+1.93, +5.32] |
| P04 | w/o Temporal Mixer | 85.07 ± 9.33 | 84.14 ± 9.81 | 84.69 ± 9.23 | +3.57 [+1.76, +5.49] | +3.81 [+2.15, +5.60] |
| P05 | w/o Quantum Q/K | 84.40 ± 8.86 | 83.63 ± 9.24 | 84.05 ± 8.97 | +4.23 [+2.64, +5.80] | +4.32 [+2.77, +5.83] |
| P06 | w/o Classical Cross-Attention | 84.36 ± 9.29 | 83.39 ± 9.72 | 83.91 ± 9.32 | +4.28 [+2.48, +5.98] | +4.56 [+2.62, +6.39] |
| P07 | w/o Quantum Residual | 84.20 ± 8.95 | 83.56 ± 9.45 | 84.08 ± 8.63 | +4.44 [+2.76, +6.28] | +4.39 [+2.76, +6.23] |
| P08 | w/o Shared/Private | 84.08 ± 9.17 | 83.50 ± 9.15 | 83.85 ± 8.97 | +4.56 [+3.12, +5.97] | +4.46 [+3.10, +5.80] |
| P09 | w/o Token Fusion | 84.67 ± 8.66 | 84.09 ± 9.00 | 84.53 ± 8.70 | +3.96 [+2.16, +5.90] | +3.87 [+2.17, +5.60] |
| P10 | w/o Raw Fusion | 84.97 ± 9.13 | 83.96 ± 9.89 | 84.51 ± 9.50 | +3.67 [+2.00, +5.35] | +4.00 [+2.22, +5.71] |
| P11 | w/o Channel Residual | 85.13 ± 7.96 | 84.55 ± 8.13 | 84.81 ± 8.18 | +3.51 [+2.29, +4.83] | +3.40 [+2.24, +4.54] |
| P12 | w/o Statistical Fusion | 85.05 ± 7.59 | 84.27 ± 7.65 | 84.72 ± 7.70 | +3.58 [+2.05, +5.13] | +3.68 [+1.97, +5.42] |
| P13 | w/o Expert Fusion | 84.94 ± 8.22 | 84.37 ± 8.52 | 84.82 ± 8.37 | +3.69 [+2.31, +5.01] | +3.58 [+2.09, +4.97] |
| P14 | w/o Class-wise Gate | 84.04 ± 8.58 | 83.11 ± 9.21 | 83.60 ± 8.73 | +4.59 [+2.88, +6.26] | +4.84 [+3.02, +6.61] |
| P15 | w/o EEG (Eye-only) | 80.11 ± 9.79 | 78.57 ± 10.66 | 79.65 ± 10.36 | +8.52 [+6.07, +11.23] | +9.39 [+6.55, +12.55] |
| P16 | w/o Eye (EEG-only) | 69.60 ± 11.28 | 68.29 ± 11.69 | 69.64 ± 10.99 | +19.04 [+14.77, +23.59] | +19.66 [+15.16, +24.46] |

