# Study 1 — K = 5 Cross-Replicate Stability & Confusion Matrices (N = 1068)

## 1. Fixed-Model Projection (Fitted on R1, Evaluated on R2 and R3 Without Refitting)
| Pair | Exact Acc | Adjacent (±1) Acc | Extreme Jump (≥3) | ARI | NMI |
|---|---:|---:|---:|---:|---:|
| **R1_vs_R2** | 65.0% | **83.6%** | 0.56% | 0.3356 | 0.3383 |
| **R1_vs_R3** | 67.6% | **84.7%** | 0.75% | 0.3791 | 0.3665 |
| **R2_vs_R3** | 63.6% | **82.9%** | 0.66% | 0.3189 | 0.3242 |

- **3-Replicate Consensus per protein:** **541/1068 (50.7%)** unanimous (`3/3` identical), **1013/1068 (94.9%)** with majority consensus (`≥2/3`), only **55/1068 (5.1%)** assigned 3 different labels.

## 2. Confusion Matrix: R1 (rows) vs. R2 Projected (cols) — Counts (Row %)
| R1 \ R2 | C0 (Rigid) | C1 (MildTerm) | C2 (InterDom) | C3 (LargeTerm) | C4 (Extreme) |
|---|---:|---:|---:|---:|---:|
| **C0** (N=363) | 269 (74%) | 53 (15%) | 38 (10%) | 2 (1%) | 1 (0%) |
| **C1** (N=293) | 56 (19%) | 181 (62%) | 19 (6%) | 37 (13%) | 0 (0%) |
| **C2** (N=169) | 30 (18%) | 20 (12%) | 96 (57%) | 13 (8%) | 10 (6%) |
| **C3** (N=163) | 3 (2%) | 33 (20%) | 22 (13%) | 94 (58%) | 11 (7%) |
| **C4** (N=80) | 0 (0%) | 0 (0%) | 21 (26%) | 5 (6%) | 54 (68%) |

## 3. Confusion Matrix: R1 (rows) vs. R3 Projected (cols) — Counts (Row %)
| R1 \ R3 | C0 (Rigid) | C1 (MildTerm) | C2 (InterDom) | C3 (LargeTerm) | C4 (Extreme) |
|---|---:|---:|---:|---:|---:|
| **C0** (N=363) | 276 (76%) | 48 (13%) | 35 (10%) | 2 (1%) | 2 (1%) |
| **C1** (N=293) | 50 (17%) | 191 (65%) | 16 (5%) | 35 (12%) | 1 (0%) |
| **C2** (N=169) | 17 (10%) | 16 (9%) | 101 (60%) | 19 (11%) | 16 (9%) |
| **C3** (N=163) | 3 (2%) | 38 (23%) | 17 (10%) | 96 (59%) | 9 (6%) |
| **C4** (N=80) | 0 (0%) | 0 (0%) | 14 (18%) | 8 (10%) | 58 (72%) |

## 4. Per-Cluster Retention (R1 → R2 & R3 Average)
| Cluster | N (R1) | Exact Match (%) | Same or Adjacent (±1) (%) |
|---|---:|---:|---:|
| **C0_Rigid** | 363 | 75.1% | 89.0% |
| **C1_MildTerm** | 293 | 63.5% | 87.5% |
| **C2_InterDom** | 169 | 58.3% | 78.4% |
| **C3_LargeTerm** | 163 | 58.3% | 76.4% |
| **C4_ExtremeHinge** | 80 | 70.0% | 78.1% |

## 5. Independent K-Means Fit on Each Replicate (R1 vs. R2 vs. R3 Separately)
| Independent Pair | Exact Acc | ARI | NMI |
|---|---:|---:|---:|
| **IndR1_vs_IndR2** | 62.9% | 0.3094 | 0.3391 |
| **IndR1_vs_IndR3** | 60.2% | 0.2919 | 0.3394 |
| **IndR2_vs_IndR3** | 61.5% | 0.2856 | 0.3286 |

### Physical Profile Consistency Across Independent Fits (R1 / R2 / R3)
| Cluster | N (R1 / R2 / R3) | RMSF Å (R1 / R2 / R3) | Hinge (R1 / R2 / R3) | Mid/Term (R1 / R2 / R3) | ≥2-Dom % (R1 / R2 / R3) | Enzyme % (R1 / R2 / R3) |
|---|---|---|---|---|---|---|
| **C0** | 363 / 303 / 259 | 0.94 / 0.92 / 0.87 | 1.23 / 1.22 / 1.21 | 0.82 / 0.89 / 0.87 | 29.2 / 25.7 / 25.5 | 36.1 / 35.3 / 35.9 |
| **C1** | 293 / 326 / 295 | 1.29 / 1.25 / 1.22 | 1.23 / 1.24 / 1.22 | 0.32 / 0.39 / 0.44 | 28.7 / 29.4 / 31.9 | 31.7 / 31.3 / 34.2 |
| **C2** | 169 / 176 / 165 | 2.01 / 2.1 / 1.87 | 1.59 / 1.64 / 1.61 | 0.75 / 0.83 / 0.93 | 49.1 / 55.7 / 53.3 | 32.0 / 33.5 / 35.2 |
| **C3** | 163 / 189 / 234 | 2.53 / 2.24 / 1.99 | 1.31 / 1.32 / 1.3 | 0.28 / 0.27 / 0.27 | 19.6 / 20.6 / 22.2 | 22.7 / 24.9 / 22.6 |
| **C4** | 80 / 74 / 115 | 5.56 / 6.12 / 5.14 | 2.35 / 2.29 / 2.11 | 0.71 / 0.64 / 0.62 | 32.5 / 27.0 / 27.0 | 16.2 / 17.6 / 20.0 |