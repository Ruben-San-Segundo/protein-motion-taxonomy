# Study 1 — Tabular Classifiers (LogReg vs. SVM-RBF vs. RF vs. MLP) vs. 2D CNN (10-Fold CV)

| Task | View | LogReg | SVM-RBF | RF | MLP | Best Tabular | Best 2D CNN |
|---|---|---:|---:|---:|---:|---:|---:|
| SWORD_binary | Seq (ESM-2) | 0.895 | 0.885 | 0.838 | 0.885 | 0.895 (LogReg) | — |
| SWORD_binary | Static (D_bar) | 0.942 | 0.947 | 0.947 | 0.937 | 0.947 (SVM-RBF) | — |
| SWORD_binary | Pure Dyn | 0.933 | 0.935 | 0.930 | 0.933 | 0.935 (SVM-RBF) | **0.947** |
| SWORD_binary | All Fusion | 0.942 | 0.934 | 0.938 | 0.936 | 0.942 (LogReg) | **0.955** |
| CATH_3class | Seq (ESM-2) | 0.730 | 0.690 | 0.629 | 0.718 | 0.730 (LogReg) | — |
| CATH_3class | Static (D_bar) | 0.737 | 0.763 | 0.788 | 0.779 | 0.788 (RF) | — |
| CATH_3class | Pure Dyn | 0.553 | 0.385 | 0.493 | 0.463 | 0.553 (LogReg) | **0.702** |
| CATH_3class | All Fusion | 0.761 | 0.731 | 0.771 | 0.744 | 0.771 (RF) | **0.730** |
| ECOD_top8 | Seq (ESM-2) | 0.504 | 0.411 | 0.392 | 0.446 | 0.504 (LogReg) | — |
| ECOD_top8 | Static (D_bar) | 0.417 | 0.395 | 0.426 | 0.382 | 0.426 (RF) | — |
| ECOD_top8 | Pure Dyn | 0.260 | 0.154 | 0.267 | 0.139 | 0.267 (RF) | — |
| ECOD_top8 | All Fusion | 0.513 | 0.454 | 0.479 | 0.457 | 0.513 (LogReg) | — |
| Enzyme_binary | Seq (ESM-2) | 0.757 | 0.809 | 0.787 | 0.770 | 0.809 (SVM-RBF) | — |
| Enzyme_binary | Static (D_bar) | 0.765 | 0.776 | 0.755 | 0.759 | 0.776 (SVM-RBF) | — |
| Enzyme_binary | Pure Dyn | 0.719 | 0.743 | 0.746 | 0.729 | 0.746 (RF) | **0.763** |
| Enzyme_binary | All Fusion | 0.762 | 0.814 | 0.800 | 0.767 | 0.814 (SVM-RBF) | **0.769** |
| GO_ATP_binding | Seq (ESM-2) | 0.737 | 0.735 | 0.711 | 0.628 | 0.737 (LogReg) | — |
| GO_ATP_binding | Static (D_bar) | 0.596 | 0.622 | 0.633 | 0.601 | 0.633 (RF) | — |
| GO_ATP_binding | Pure Dyn | 0.614 | 0.589 | 0.615 | 0.547 | 0.615 (RF) | **0.615** |
| GO_ATP_binding | All Fusion | 0.735 | 0.722 | 0.698 | 0.590 | 0.735 (LogReg) | **0.594** |
| GO_DNA_binding | Seq (ESM-2) | 0.704 | 0.638 | 0.625 | 0.546 | 0.704 (LogReg) | — |
| GO_DNA_binding | Static (D_bar) | 0.551 | 0.516 | 0.580 | 0.540 | 0.580 (RF) | — |
| GO_DNA_binding | Pure Dyn | 0.638 | 0.544 | 0.636 | 0.558 | 0.638 (LogReg) | **0.644** |
| GO_DNA_binding | All Fusion | 0.701 | 0.649 | 0.637 | 0.497 | 0.701 (LogReg) | **0.638** |
| Motion_K5_300ns | Seq (ESM-2) | 0.307 | 0.285 | 0.285 | 0.289 | 0.307 (LogReg) | — |
| Motion_K5_300ns | Static (D_bar) | 0.454 | 0.476 | 0.441 | 0.458 | 0.476 (SVM-RBF) | — |