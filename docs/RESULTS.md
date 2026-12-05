# Eye4Brain — Experimental Results

Complete benchmark results for **Eye4Brain** on **SEED-IV** (15 subjects, 4 classes) and **SEED-V** (16 subjects, 5 classes) under both **Cross-Subject (Leave-One-Subject-Out)** and **Subject-Dependent (Disjoint Trial-Group Split)** protocols.

> All runs use seeds **7** and **42** over 150 epochs. Cohort metrics average seeds within each subject first, then report **Mean ± SD** (sample SD, $N-1$ degrees of freedom) across subjects.

## 1. Summary Benchmark Table

| Dataset | Protocol | Subjects | Runs | Accuracy (%) | Balanced Acc (%) | Macro P (%) | Macro R (%) | Macro-F1 (%) | Weighted F1 (%) | κ | MCC | Macro OVR AUC (%) | Weighted OVR AUC (%) | Active Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SEED-IV** | Cross-Subject (LOSO) | 15 | 30 | **84.39 ± 4.63** | 84.44 ± 4.55 | 84.66 ± 4.63 | 84.44 ± 4.55 | **84.30 ± 4.61** | 84.31 ± 4.66 | 0.79 ± 0.06 | 0.79 ± 0.06 | **95.49 ± 2.09** | 95.46 ± 2.13 | 228,880 (48 Q) |
| **SEED-IV** | Subject-Dependent | 15 | 30 | **89.51 ± 5.00** | 89.58 ± 4.95 | 90.11 ± 4.81 | 89.58 ± 4.95 | **89.44 ± 4.99** | 89.48 ± 5.00 | 0.86 ± 0.07 | 0.86 ± 0.07 | **96.96 ± 2.03** | 96.94 ± 2.10 | 228,880 (48 Q) |
| **SEED-V** | Cross-Subject (LOSO) | 16 | 32 | **85.85 ± 6.95** | 85.37 ± 7.34 | 86.67 ± 6.81 | 85.37 ± 7.34 | **85.21 ± 7.45** | 85.61 ± 7.10 | 0.82 ± 0.09 | 0.83 ± 0.09 | **96.38 ± 3.49** | 96.35 ± 3.52 | 229,773 (48 Q) |
| **SEED-V** | Subject-Dependent | 16 | 32 | **88.64 ± 7.34** | 88.18 ± 7.74 | 89.89 ± 6.72 | 88.18 ± 7.74 | **87.95 ± 7.98** | 88.31 ± 7.74 | 0.86 ± 0.09 | 0.86 ± 0.09 | **97.30 ± 2.92** | 97.23 ± 2.98 | 229,773 (48 Q) |

## 2. Aggregated Confusion Matrices

![Aggregated Confusion Matrices](../assets/figures/confusion_matrices_2x2.png)

## 3. Per-Class Performance (Pooled Across All Folds and Seeds)

### SEED-IV — Cross-Subject (LOSO)

| Class | Precision (%) | Recall (%) | F1 (%) | Mean OVR ROC-AUC (%) | Pooled Support |
|---|---:|---:|---:|---:|---:|
| Neutral (0) | 90.15 | 89.91 | 90.03 | 98.07 | 2,696 |
| Sad (1) | 81.14 | 78.47 | 79.78 | 92.70 | 2,824 |
| Fear (2) | 82.08 | 86.73 | 84.34 | 95.95 | 2,388 |
| Happy (3) | 84.17 | 82.86 | 83.51 | 95.26 | 2,240 |

Pooled confusion matrix (rows = true class, columns = predicted class):

```text
           Neutral      Sad     Fear    Happy
  Neutral     2424      134       15      123
      Sad       86     2216      372      150
     Fear       42      199     2071       76
    Happy      137      182       65     1856
```

### SEED-IV — Subject-Dependent

| Class | Precision (%) | Recall (%) | F1 (%) | Mean OVR ROC-AUC (%) | Pooled Support |
|---|---:|---:|---:|---:|---:|
| Neutral (0) | 93.47 | 94.09 | 93.78 | 98.70 | 1,354 |
| Sad (1) | 88.87 | 84.58 | 86.67 | 94.95 | 1,407 |
| Fear (2) | 86.13 | 92.36 | 89.14 | 97.38 | 1,204 |
| Happy (3) | 89.47 | 87.22 | 88.33 | 96.80 | 1,111 |

Pooled confusion matrix (rows = true class, columns = predicted class):

```text
           Neutral      Sad     Fear    Happy
  Neutral     1274       42        1       37
      Sad       23     1190      147       47
     Fear       16       46     1112       30
    Happy       50       61       31      969
```

### SEED-V — Cross-Subject (LOSO)

| Class | Precision (%) | Recall (%) | F1 (%) | Mean OVR ROC-AUC (%) | Pooled Support |
|---|---:|---:|---:|---:|---:|
| Disgust (0) | 80.00 | 72.92 | 76.29 | 94.04 | 1,344 |
| Fear (1) | 87.50 | 87.50 | 87.50 | 96.77 | 1,568 |
| Sad (2) | 84.66 | 85.71 | 85.19 | 94.74 | 2,016 |
| Neutral (3) | 92.83 | 96.02 | 94.40 | 99.35 | 1,632 |
| Happy (4) | 82.30 | 84.68 | 83.47 | 96.98 | 1,312 |

Pooled confusion matrix (rows = true class, columns = predicted class):

```text
           Disgust     Fear      Sad  Neutral    Happy
  Disgust      980       52      100       56      156
     Fear       46     1372      112        7       31
      Sad       93      114     1728       30       51
  Neutral       11       17       36     1567        1
    Happy       95       13       65       28     1111
```

### SEED-V — Subject-Dependent

| Class | Precision (%) | Recall (%) | F1 (%) | Mean OVR ROC-AUC (%) | Pooled Support |
|---|---:|---:|---:|---:|---:|
| Disgust (0) | 84.78 | 79.19 | 81.89 | 95.58 | 668 |
| Fear (1) | 92.44 | 90.69 | 91.56 | 98.63 | 795 |
| Sad (2) | 86.81 | 88.00 | 87.40 | 95.17 | 1,017 |
| Neutral (3) | 91.52 | 98.13 | 94.71 | 99.44 | 803 |
| Happy (4) | 86.76 | 85.04 | 85.89 | 97.69 | 655 |

Pooled confusion matrix (rows = true class, columns = predicted class):

```text
           Disgust     Fear      Sad  Neutral    Happy
  Disgust      529       10       47       35       47
     Fear       16      721       44        7        7
      Sad       30       38      895       23       31
  Neutral        0        3       12      788        0
    Happy       49        8       33        8      557
```

## 4. Per-Subject Accuracy Breakdown

![Per-Subject Recognition Accuracy](../assets/figures/per_subject_accuracy.png)

### SEED-IV — Cross-Subject (LOSO)

| Subject | Seed 7 Acc (%) | Seed 42 Acc (%) | Mean Acc (%) | Mean Macro-F1 (%) |
|---:|---:|---:|---:|---:|
| S01 | 83.24 | 84.97 | **84.10** | 83.44 |
| S02 | 95.09 | 93.64 | **94.37** | 94.32 |
| S03 | 85.26 | 87.57 | **86.41** | 86.09 |
| S04 | 87.28 | 84.68 | **85.98** | 85.38 |
| S05 | 89.31 | 89.31 | **89.31** | 89.44 |
| S06 | 78.90 | 75.72 | **77.31** | 77.69 |
| S07 | 85.26 | 85.26 | **85.26** | 85.50 |
| S08 | 89.02 | 88.44 | **88.73** | 88.91 |
| S09 | 79.77 | 78.03 | **78.90** | 78.82 |
| S10 | 83.24 | 80.06 | **81.65** | 81.27 |
| S11 | 78.32 | 78.90 | **78.61** | 78.54 |
| S12 | 81.21 | 83.24 | **82.22** | 82.21 |
| S13 | 83.04 | 83.04 | **83.04** | 82.89 |
| S14 | 89.88 | 86.71 | **88.29** | 88.12 |
| S15 | 83.24 | 80.06 | **81.65** | 81.92 |

### SEED-IV — Subject-Dependent

| Subject | Seed 7 Acc (%) | Seed 42 Acc (%) | Mean Acc (%) | Mean Macro-F1 (%) |
|---:|---:|---:|---:|---:|
| S01 | 91.43 | 84.88 | **88.16** | 87.71 |
| S02 | 97.11 | 98.27 | **97.69** | 97.59 |
| S03 | 80.81 | 89.66 | **85.23** | 85.16 |
| S04 | 91.95 | 86.71 | **89.33** | 89.22 |
| S05 | 93.02 | 95.38 | **94.20** | 94.23 |
| S06 | 81.98 | 80.35 | **81.16** | 81.44 |
| S07 | 94.22 | 90.70 | **92.46** | 92.47 |
| S08 | 97.69 | 95.38 | **96.53** | 96.62 |
| S09 | 90.75 | 81.50 | **86.12** | 86.24 |
| S10 | 91.95 | 86.78 | **89.37** | 88.72 |
| S11 | 81.50 | 85.55 | **83.53** | 83.38 |
| S12 | 83.33 | 83.82 | **83.57** | 83.48 |
| S13 | 91.30 | 85.96 | **88.63** | 88.78 |
| S14 | 91.28 | 95.38 | **93.33** | 93.11 |
| S15 | 93.10 | 93.68 | **93.39** | 93.45 |

### SEED-V — Cross-Subject (LOSO)

| Subject | Seed 7 Acc (%) | Seed 42 Acc (%) | Mean Acc (%) | Mean Macro-F1 (%) |
|---:|---:|---:|---:|---:|
| S01 | 93.09 | 93.90 | **93.50** | 93.68 |
| S02 | 80.08 | 79.67 | **79.88** | 78.58 |
| S03 | 84.55 | 86.59 | **85.57** | 86.00 |
| S04 | 83.74 | 86.59 | **85.16** | 84.28 |
| S05 | 78.86 | 73.98 | **76.42** | 75.02 |
| S06 | 89.84 | 85.37 | **87.61** | 87.56 |
| S07 | 88.62 | 86.99 | **87.81** | 86.81 |
| S08 | 87.40 | 85.77 | **86.59** | 85.91 |
| S09 | 91.87 | 88.21 | **90.04** | 89.07 |
| S10 | 67.07 | 65.85 | **66.46** | 64.56 |
| S11 | 87.40 | 88.21 | **87.81** | 88.19 |
| S12 | 85.77 | 85.77 | **85.77** | 84.66 |
| S13 | 89.02 | 85.77 | **87.39** | 86.91 |
| S14 | 86.18 | 84.96 | **85.57** | 84.39 |
| S15 | 93.09 | 94.72 | **93.91** | 94.06 |
| S16 | 92.28 | 95.93 | **94.11** | 93.59 |

### SEED-V — Subject-Dependent

| Subject | Seed 7 Acc (%) | Seed 42 Acc (%) | Mean Acc (%) | Mean Macro-F1 (%) |
|---:|---:|---:|---:|---:|
| S01 | 87.90 | 95.16 | **91.53** | 90.69 |
| S02 | 86.61 | 91.67 | **89.14** | 89.44 |
| S03 | 91.94 | 90.08 | **91.01** | 91.03 |
| S04 | 90.16 | 95.90 | **93.03** | 92.65 |
| S05 | 68.03 | 77.42 | **72.72** | 69.62 |
| S06 | 93.55 | 83.87 | **88.71** | 87.42 |
| S07 | 91.87 | 91.80 | **91.84** | 90.19 |
| S08 | 89.34 | 87.20 | **88.27** | 87.94 |
| S09 | 90.32 | 93.50 | **91.91** | 91.12 |
| S10 | 67.20 | 71.54 | **69.37** | 67.69 |
| S11 | 97.56 | 87.70 | **92.63** | 92.92 |
| S12 | 93.39 | 88.43 | **90.91** | 89.87 |
| S13 | 87.80 | 86.07 | **86.94** | 87.23 |
| S14 | 91.06 | 87.70 | **89.38** | 88.48 |
| S15 | 89.60 | 96.03 | **92.81** | 93.25 |
| S16 | 97.54 | 98.37 | **97.96** | 97.70 |

