# Study 1 — K = 5 Clustering with All 3 Replicates (300 ns Ensemble) vs. Individual Replicates (N = 1068)

## 1. Internal Clustering Quality (Single 100 ns vs. 3-Replicate 300 ns Ensemble)
| Strategy | Silhouette ↑ | Calinski–Harabasz ↑ | Davies–Bouldin ↓ |
|---|---:|---:|---:|
| **R1_only (100ns)** | 0.2398 | 419.2 | 1.380 |
| **R2_only (100ns)** | 0.2183 | 400.8 | 1.370 |
| **R3_only (100ns)** | 0.2173 | 414.2 | 1.370 |
| **3Rep_Mean (300ns)** | 0.2200 | 456.3 | 1.360 |
| **3Rep_Pooled (3204 traj)** | 0.2190 | 1227.3 | 1.388 |

## 2. Agreement: 3-Replicate Ensemble vs. Each Individual Replicate
| Comparison | Exact Acc | Adjacent (±1) Acc | ARI | NMI |
|---|---:|---:|---:|---:|
| **3RepMean_vs_IndR1** | 49.7% | 95.7% | 0.4265 | 0.5008 |
| **3RepMean_vs_IndR2** | 49.8% | 92.2% | 0.4574 | 0.4924 |
| **3RepMean_vs_IndR3** | 51.3% | 93.5% | 0.5129 | 0.5262 |
| **3RepMean_vs_ProjR1** | 76.0% | 93.9% | 0.4896 | 0.5161 |
| **3RepMean_vs_ProjR2** | 75.9% | 92.4% | 0.4906 | 0.5001 |
| **3RepMean_vs_ProjR3** | 78.9% | 94.9% | 0.5453 | 0.5534 |
| **3RepMean_vs_PooledMean** | 57.3% | 98.7% | 0.7140 | 0.7577 |
| **Pooled_R1_vs_R2** | 64.2% | 82.4% | 0.3150 | 0.3462 |
| **Pooled_R1_vs_R3** | 63.9% | 83.4% | 0.3162 | 0.3391 |
| **Pooled_R2_vs_R3** | 62.3% | 81.5% | 0.2890 | 0.3213 |

## 3. Physical Profiles of the 3-Replicate Ensemble Taxonomy (K = 5, 300 ns per protein)
| Cluster | N (%) | RMSF (Å) | PC1–3 (%) | LPF 2ns (%) | Hinge | Mid/Term | DCCM p5 | ≥2-Dom (%) | Enzyme (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** | 258 (24.2%) | 0.89 | 45.9 | 52.7 | 1.22 | 0.93 | -0.31 | 25.6 | 34.1 |
| **C1** | 302 (28.3%) | 1.19 | 56.6 | 59.6 | 1.24 | 0.45 | -0.36 | 30.5 | 35.1 |
| **C2** | 236 (22.1%) | 1.88 | 72.8 | 68.0 | 1.27 | 0.28 | -0.5 | 24.2 | 24.2 |
| **C3** | 154 (14.4%) | 2.02 | 69.0 | 63.9 | 1.65 | 0.8 | -0.57 | 55.8 | 34.4 |
| **C4** | 118 (11.0%) | 4.8 | 78.0 | 76.3 | 2.04 | 0.6 | -0.65 | 25.4 | 20.3 |

## 4. Significant Functional Enrichments on 3-Replicate Ensemble (FDR < 0.10)
| Cluster | Ontology | Term | In Cluster / Total | Odds | p-val | q-FDR |
|---|---|---|---:|---:|---:|---:|
| C2 | go_p | regulation of DNA-templated transcription | 11/21 | 4.02 | 2.07e-03 | 0.0985 |
| C4 | go_p | negative regulation of transcription by RNA polymerase II | 7/18 | 5.38 | 1.90e-03 | 0.0985 |
| C4 | go_c | nucleoplasm | 17/55 | 4.04 | 3.26e-05 | 0.0024 |
| C4 | go_c | chromatin | 9/18 | 8.63 | 3.77e-05 | 0.0024 |
| C4 | go_c | nucleus | 23/115 | 2.26 | 1.98e-03 | 0.0824 |
| C0 | ec_top | EC3_Hydrolases | 35/97 | 1.89 | 3.88e-03 | 0.0776 |
| C2 | ec_top | Non-Enzyme | 166/669 | 1.55 | 3.25e-03 | 0.0776 |

## 5. Confusion Matrix: 3-Rep Ensemble (rows) vs. Individual R1 Fit (cols)
| 3RepMean \ IndR1 | C0 | C1 | C2 | C3 | C4 |
|---|---:|---:|---:|---:|---:|
| **C0** (N=258) | 247 (96%) | 6 (2%) | 5 (2%) | 0 (0%) | 0 (0%) |
| **C1** (N=302) | 94 (31%) | 184 (61%) | 22 (7%) | 2 (1%) | 0 (0%) |
| **C2** (N=236) | 1 (0%) | 99 (42%) | 16 (7%) | 120 (51%) | 0 (0%) |
| **C3** (N=154) | 21 (14%) | 4 (3%) | 113 (73%) | 10 (6%) | 6 (4%) |
| **C4** (N=118) | 0 (0%) | 0 (0%) | 13 (11%) | 31 (26%) | 74 (63%) |