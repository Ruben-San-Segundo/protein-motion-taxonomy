# Study 1 — Predicting K = 5 Motion Regimes from Sequence & Static Structure (N = 1,068, 10-Fold CV × 5 Seeds)

## MotionCluster_5class_R1 (Class counts: [363, 293, 169, 163, 80])
| Input View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.3068 ± 0.0121** | [0.2702, 0.3312] | 0.3053 | 0.2116 |
| `Static (D_bar)` | Macro-F1 | **0.4597 ± 0.0056** | [0.4253, 0.4922] | 0.4786 | 0.1730 |
| `Static + Sequence (D_bar + ESM-2)` | Macro-F1 | **0.4337 ± 0.0082** | [0.3958, 0.4646] | 0.4292 | 0.2014 |
- Paired 10-fold t-test `Static vs. Sequence`: *p* = `7.00e-06` | `Fusion vs. Static`: *p* = `0.2554`

## MotionCluster_5class_3RepMean (Class counts: [258, 302, 236, 154, 118])
| Input View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.3160 ± 0.0080** | [0.2752, 0.3345] | 0.3156 | 0.2110 |
| `Static (D_bar)` | Macro-F1 | **0.4536 ± 0.0074** | [0.4243, 0.4833] | 0.4690 | 0.1886 |
| `Static + Sequence (D_bar + ESM-2)` | Macro-F1 | **0.4127 ± 0.0044** | [0.3762, 0.4364] | 0.4103 | 0.2083 |
- Paired 10-fold t-test `Static vs. Sequence`: *p* = `2.00e-06` | `Fusion vs. Static`: *p* = `0.0115`
