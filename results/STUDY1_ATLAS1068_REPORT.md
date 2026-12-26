# Study 1 — Full ATLAS Non-Redundant Report (N = 1068, 10-Fold CV × 5 Seeds)

## 1. Direct Space Alignment (Linear CKA)
```json
{
  "Seq_vs_Static": 0.1036,
  "Seq_vs_DynR1": 0.044,
  "Static_vs_DynR1": 0.1569,
  "DynR1_vs_DynR2": 0.6747,
  "Seq_vs_GO": 0.027,
  "Static_vs_GO": 0.0276,
  "DynR1_vs_GO": 0.0189
}
```

## 2. Unsupervised Motion Taxonomy (K=4) & Cross-Replicate Reproducibility (R1 vs R2 vs R3)
- **Reproducibility:** `R1 vs R2`: Acc=0.7125, ARI=0.3732, NMI=0.3602 | `R1 vs R3`: Acc=0.7013, ARI=0.3681 | `R2 vs R3`: Acc=0.6901, ARI=0.3502
- **Orthogonality:** `Motion vs CATH`: NMI=0.011 | `Motion vs SWORD`: NMI=0.0004 | `Motion vs Enzyme`: NMI=0.0107

| Cluster | N | RMSF (Å) | PC1–3 (%) | LPF 2ns (%) | Hinge | Mid/Term | DCCM p5 | ≥2-Dom (%) | Enzyme (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 423 | 0.99 | 48.0 | 53.7 | 1.24 | 0.79 | -0.33 | 31.0 | 35.5 |
| C1 | 311 | 1.38 | 65.0 | 63.7 | 1.25 | 0.33 | -0.39 | 29.3 | 32.8 |
| C2 | 272 | 2.57 | 75.4 | 69.7 | 1.51 | 0.5 | -0.61 | 32.7 | 24.6 |
| C3 | 62 | 6.04 | 81.2 | 80.7 | 2.5 | 0.71 | -0.68 | 32.3 | 14.5 |

## 3. Functional Enrichment (GO-MF, FDR q < 0.10)
| Cluster | GO-MF Term | In Cluster / Total | Odds | p-val | q-FDR |
|---|---|---:|---:|---:|---:|
| C2 | identical protein binding | 36/82 | 2.49 | 1.19e-04 | 0.0119 |

## 4. 10-Fold Stratified CV Cross-Modal Results (5 Seeds Mean ± SD)

### CATH_3class (N=764)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.7286 ± 0.0050** | [0.6963, 0.7609] | 0.7306 | 0.3363 |
| `Static (D_bar)` | Macro-F1 | **0.7408 ± 0.0086** | [0.7045, 0.7698] | 0.7482 | 0.3380 |
| `Pure Dynamics (R1)` | Macro-F1 | **0.5540 ± 0.0107** | [0.5187, 0.5857] | 0.5652 | 0.3049 |
| `Full Video (Stat+Dyn)` | Macro-F1 | **0.7404 ± 0.0107** | [0.7168, 0.7816] | 0.7446 | 0.3299 |
| `All Fusion (Vid+ESM2)` | Macro-F1 | **0.7592 ± 0.0060** | [0.7271, 0.7939] | 0.7576 | 0.3263 |

### ECOD_top8 (N=835)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.5063 ± 0.0056** | [0.4699, 0.5352] | 0.5093 | 0.1287 |
| `Static (D_bar)` | Macro-F1 | **0.4238 ± 0.0055** | [0.3840, 0.4487] | 0.4339 | 0.1133 |
| `Pure Dynamics (R1)` | Macro-F1 | **0.2548 ± 0.0050** | [0.2270, 0.2871] | 0.2705 | 0.1236 |
| `Full Video (Stat+Dyn)` | Macro-F1 | **0.4001 ± 0.0035** | [0.3688, 0.4373] | 0.4030 | 0.1293 |
| `All Fusion (Vid+ESM2)` | Macro-F1 | **0.5168 ± 0.0055** | [0.4804, 0.5432] | 0.5200 | 0.1263 |

### SWORD_binary (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.8926 ± 0.0039** | [0.8760, 0.9134] | 0.7937 | 0.5201 |
| `Static (D_bar)` | ROC-AUC | **0.9418 ± 0.0010** | [0.9274, 0.9547] | 0.8676 | 0.4641 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.9348 ± 0.0016** | [0.9147, 0.9483] | 0.8725 | 0.4962 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.9444 ± 0.0011** | [0.9280, 0.9559] | 0.8727 | 0.4712 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.9377 ± 0.0029** | [0.9279, 0.9542] | 0.8491 | 0.5122 |

### Enzyme_binary (N=997)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.7512 ± 0.0053** | [0.7243, 0.7862] | 0.6868 | 0.5098 |
| `Static (D_bar)` | ROC-AUC | **0.7553 ± 0.0051** | [0.7326, 0.7944] | 0.6968 | 0.4619 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.7197 ± 0.0066** | [0.6837, 0.7501] | 0.6735 | 0.4656 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.7396 ± 0.0067** | [0.7163, 0.7815] | 0.6840 | 0.4475 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.7578 ± 0.0060** | [0.7306, 0.7917] | 0.6959 | 0.4931 |

### EC_6class (N=317)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.3587 ± 0.0114** | [0.3134, 0.4319] | 0.3572 | 0.1589 |
| `Static (D_bar)` | Macro-F1 | **0.1925 ± 0.0054** | [0.1528, 0.2285] | 0.2050 | 0.1554 |
| `Pure Dynamics (R1)` | Macro-F1 | **0.1508 ± 0.0060** | [0.1246, 0.2023] | 0.1494 | 0.1621 |
| `Full Video (Stat+Dyn)` | Macro-F1 | **0.1893 ± 0.0108** | [0.1536, 0.2339] | 0.1874 | 0.1897 |
| `All Fusion (Vid+ESM2)` | Macro-F1 | **0.3292 ± 0.0120** | [0.2725, 0.4008] | 0.3286 | 0.1402 |

### GO_ATP_binding (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.7325 ± 0.0061** | [0.6846, 0.7861] | 0.5734 | 0.4613 |
| `Static (D_bar)` | ROC-AUC | **0.5932 ± 0.0111** | [0.5296, 0.6597] | 0.5767 | 0.4770 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.6246 ± 0.0092** | [0.5558, 0.6736] | 0.5728 | 0.5627 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.5891 ± 0.0078** | [0.5227, 0.6463] | 0.5548 | 0.5461 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.7332 ± 0.0044** | [0.6871, 0.7844] | 0.5667 | 0.4865 |

### GO_RNA_binding (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.7063 ± 0.0103** | [0.6324, 0.7637] | 0.5737 | 0.4808 |
| `Static (D_bar)` | ROC-AUC | **0.5655 ± 0.0058** | [0.5125, 0.6442] | 0.5237 | 0.4375 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.4967 ± 0.0131** | [0.4279, 0.5716] | 0.4907 | 0.4994 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.5573 ± 0.0078** | [0.4964, 0.6338] | 0.5180 | 0.4349 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.6922 ± 0.0161** | [0.6269, 0.7528] | 0.5485 | 0.4731 |

### GO_DNA_binding (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.6993 ± 0.0077** | [0.6346, 0.7727] | 0.5604 | 0.5139 |
| `Static (D_bar)` | ROC-AUC | **0.5408 ± 0.0117** | [0.4752, 0.6241] | 0.5371 | 0.4570 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.6184 ± 0.0162** | [0.5739, 0.6994] | 0.5493 | 0.4993 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.5524 ± 0.0200** | [0.4891, 0.6446] | 0.5232 | 0.4770 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.6852 ± 0.0122** | [0.6309, 0.7681] | 0.5680 | 0.5230 |

### GO_zinc_ion_binding (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | ROC-AUC | **0.7046 ± 0.0100** | [0.6424, 0.7795] | 0.5874 | 0.5758 |
| `Static (D_bar)` | ROC-AUC | **0.5566 ± 0.0196** | [0.4616, 0.6030] | 0.5320 | 0.3995 |
| `Pure Dynamics (R1)` | ROC-AUC | **0.5377 ± 0.0214** | [0.4764, 0.6284] | 0.5188 | 0.4169 |
| `Full Video (Stat+Dyn)` | ROC-AUC | **0.5969 ± 0.0117** | [0.5044, 0.6611] | 0.5435 | 0.3496 |
| `All Fusion (Vid+ESM2)` | ROC-AUC | **0.6772 ± 0.0131** | [0.6088, 0.7511] | 0.5735 | 0.4984 |

### MotionCluster_4class (N=1068)
| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |
|---|---|---:|---|---:|---:|
| `Sequence (ESM-2)` | Macro-F1 | **0.3615 ± 0.0081** | [0.3326, 0.4005] | 0.3571 | 0.2504 |
| `Static (D_bar)` | Macro-F1 | **0.5087 ± 0.0024** | [0.4725, 0.5437] | 0.5388 | 0.2292 |