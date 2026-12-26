# Protein Motion Taxonomy: Relating Dynamics to Structure and Function

Official reproducibility repository for the manuscript:

> **Protein Motion Taxonomy: Relating Dynamics to Structure and Function**  
> **Claudia San-Segundo-Martín**¹ (`claudia.sansegundo@estudiante.uam.es`), **Rodrigo San-Segundo-Martín**² (`rodrigosansegundomartin@mo.educagsd.es`), **Esther Martín-Jiménez**³ (`emartinj@salud.madrid.org`), **Rubén San-Segundo**⁴* (`ruben.sansegundo@upm.es`)  
> ¹ Faculty of Medicine, Universidad Autónoma de Madrid (UAM), 28029 Madrid, Spain  
> ² Gredos San Diego Moratalaz, 28030 Madrid, Spain  
> ³ Centro de Salud Los Alpes, 28022 Madrid, Spain  
> ⁴ Grupo de Tecnología del Habla y Aprendizaje Automático (**GTHAU**), Information Processing and Telecommunications Center, E.T.S.I. de Telecomunicación, Universidad Politécnica de Madrid (UPM), Avda. Complutense 30, 28040 Madrid, Spain  
> \* Correspondence: `ruben.sansegundo@upm.es`

Repository URL: [`https://github.com/Ruben-San-Segundo/protein-motion-taxonomy`](https://github.com/Ruben-San-Segundo/protein-motion-taxonomy)

---

## Visual Overview

<p align="center">
  <img src="figures/fig1_framework_architecture.png" alt="Study 1 Workflow Architecture" width="96%"/>
</p>
<p align="center"><em><b>Figure 1.</b> End-to-end workflow organized into its three core contributions: (1) reference-free pairwise distance video, normalized compaction maps, and dynamical features; (2) cross-modal classification benchmark; and (3) unsupervised K = 5 protein motion taxonomy over 300 ns ensembles.</em></p>

---

## Key Highlights & Public Datasets

This study relies exclusively on **publicly available datasets**:
- **ATLAS Molecular Dynamics Database** ([https://www.dsimb.inserm.fr/ATLAS/](https://www.dsimb.inserm.fr/ATLAS/)): all **1,068 non-redundant proteins**, each simulated in three independent explicit-solvent 100 ns replicates (`R1`, `R2`, `R3`; **320.4 µs** total).
- **UniProt** ([https://www.uniprot.org/](https://www.uniprot.org/)): Enzyme Commission (EC) numbers and Gene Ontology (GO: MF, BP, CC) functional annotations.

### 1. Reference-Free Distance Videos & Normalized Compaction Matrices

Each 3D $C_\alpha$ trajectory is converted into an $SE(3)$-invariant pairwise distance video $D_{ij}(t)$, decoupling static geometry ($\bar{D}_{ij}$) from pure internal dynamics ($\sigma_{ij}$, $\Delta D_{ij}(t)$, low-pass collective energy ratio $E_{\text{LPF}}$, inter-domain hinge ratio, and a 16-dimensional motion signature $\mathbf{s}$).

<p align="center">
  <img src="figures/fig2_video_frames.png" alt="Pairwise Distance Video Frames" width="92%"/>
</p>

To normalize spatial geometry by sequence separation $|j - i|$, the framework introduces two **normalized compaction matrices**:
$$F_{ij}^{(\nu)} = 1 - \frac{\bar{D}_{ij}}{|j - i|^\nu \cdot d_0}, \quad d_0 = 3.80\,\text{\AA}$$
comparing **linear compaction** ($\nu = 1.0$, sharpening local $\alpha$-helix vs. $\beta$-sheet contrast near the diagonal) with **Flory polymer scaling** ($\nu = 0.5$, preserving long-range tertiary and inter-domain contrast).

<p align="center">
  <img src="figures/compaction_matrix_comparison.png" alt="Normalized Compaction Matrix Comparison" width="92%"/>
</p>

### 2. Cross-Modal Coupling & Whole-Protein Classification Benchmark

- **3.6× stronger structure–dynamics coupling:** Static 3D geometry aligns with molecular dynamics **3.6× more strongly** than primary sequence ($\text{Linear CKA} = 0.157$ vs. $0.044$), while replicate-to-replicate dynamical consistency reaches $\text{CKA} = 0.675$.
- **Normalized compaction lifts 2D CNNs across all tasks:** Adding $F_{ij}^{(1.0)}$ and $F_{ij}^{(0.5)}$ to `CNN Full Video (+Aug)` raises `SWORD` multi-domain recognition to **0.963 ROC-AUC** (`+0.067` over ESM-2, $p < 0.005$), `CATH` structural class to **0.779 Macro-F1** (`+0.049` over raw $\bar{D}_{ij}$), and `GO DNA binding` to **0.650 ROC-AUC**.
- **Complementary traditional ML:** Non-linear ML excels with global ESM-2 or static features (**0.814 ROC-AUC** on `Enzyme` via `All Fusion SVM-RBF`, **0.789 Macro-F1** on `CATH` via `Static RF`, and **0.476 Macro-F1** on `Motion K = 5` via `Static SVM-RBF`, `+0.169` over ESM-2).

<p align="center">
  <img src="figures/fig4_cnn_resolution_aug_ablation.png" alt="2D CNN Resolution and Augmentation Ablation" width="92%"/>
</p>

### 3. Unsupervised 5-Regime Protein Motion Taxonomy (300 ns Ensemble)

Clustering the 16-dimensional motion signatures averaged across `R1–R3` (300 ns per protein) uncovers **five reproducible regimes** (`C0: Rigid Core`, `C1: Mild Terminal`, `C2: Large Terminal`, `C3: Inter-Domain Hinge`, `C4: Extreme Collective`) with **94.9% majority consensus** across replicates (`< 0.8%` extreme jumps) and near-orthogonality to static folds (`CATH NMI = 0.011`, `SWORD NMI = 0.016`). Averaging 300 ns reveals **7 BH-FDR significant enrichments** ($q < 0.10$), including `EC3_Hydrolases` in `C0` ($1.89\times$), multi-domain proteins in `C3` (55.8%), transcriptional regulators in `C2` ($4.02\times$), and `chromatin` ($8.63\times$, $q = 0.0024$) / `nucleoplasm` ($4.04\times$) in `C4`.

<p align="center">
  <img src="figures/fig5_motion_taxonomy_k5.png" alt="Unsupervised K=5 Motion Taxonomy" width="92%"/>
</p>

---

## Interactive Bilingual Dashboards (English & Spanish)

Self-contained interactive HTML dashboards designed to explain the paper and its contributions visually (no server required — open directly in any modern browser):

- **English Dashboard:** [`dashboard/protein_motion_dashboard_en.html`](dashboard/protein_motion_dashboard_en.html)
- **Spanish Dashboard (Español):** [`dashboard/protein_motion_dashboard_es.html`](dashboard/protein_motion_dashboard_es.html)

Features include:
- **Animated 3D Molecular Viewer** across 100 ns ATLAS trajectories (`R1/R2/R3` switching, RMSF/secondary-structure/domain coloring) with an interactive **Low-Pass 6 ns Motion Filter** toggle (suppresses fast thermal jitter to highlight slow collective domain motions) and synchronized live $\Delta D_{ij}(t)$ distance videos.
- **Interactive Paper Explorer** covering the 5 motion regimes, 7 BH-FDR biological enrichments, Linear CKA alignment, unified 10-fold CV benchmark, publication figures, and a biomedical self-check quiz.

---

## Repository Structure

```text
protein-motion-taxonomy/
├── scripts/
│   ├── 01_data/
│   │   ├── prepare_atlas_nr1068.py                 # Download & cache 1,068 NR ATLAS R1/R2/R3 trajectories
│   │   └── fetch_atlas_uniprot_go_ec.py            # Fetch UniProt GO (MF/BP/CC) & EC annotations
│   ├── 02_benchmark/
│   │   ├── run_study1_full_atlas1068.py            # Linear CKA + 10-fold CV cross-modal baselines
│   │   ├── benchmark_tabular_classifiers_1068.py   # LR, SVM-RBF, RF, MLP across all feature views
│   │   ├── test_compaction_matrix.py               # Controlled 64x64 linear vs. Flory compaction ablation
│   │   └── run_study1_cnn_aug_1068.py              # Multi-resolution 2D CNN (256->32) + compaction & aug
│   ├── 03_taxonomy/
│   │   ├── analyze_k_taxonomy_1068.py              # K = 2..7 internal quality, stability & enrichment
│   │   ├── analyze_k5_replicates_1068.py           # K = 5 cross-replicate confusion matrices (R1/R2/R3)
│   │   ├── compare_3rep_ensemble_clustering_k5.py  # 300 ns 3-replicate ensemble vs. single replicates
│   │   └── eval_motion_cluster_k5_1068.py          # 10-fold CV predictability of K = 5 regimes
│   └── 04_figures/
│       ├── generate_fig1_and_video.py              # Figures 1 & 2 (pipeline diagram + 5-frame video)
│       ├── generate_paper1_figures.py              # Figures 3, 4 & 5 (archetypes, CKA/CV, K=5 taxonomy)
│       └── generate_fig4_cnn.py                    # Figure 6 (2D CNN resolution & augmentation ablation)
├── dashboard/
│   ├── protein_motion_dashboard_en.html            # Self-contained interactive 3D dashboard (English)
│   └── protein_motion_dashboard_es.html            # Self-contained interactive 3D dashboard (Español)
├── results/                                        # Final JSON metrics and Markdown summary reports (N=1,068)
├── figures/                                        # Publication figures (300 DPI PNGs, Figures 1–7)
├── requirements.txt
├── LICENSE                                         # Apache License 2.0
└── .gitignore
```

---

## Quick Start (Reproduction)

```bash
pip install -r requirements.txt

# 1. Fetch ATLAS NR (N=1,068, R1/R2/R3) and UniProt GO/EC annotations
python scripts/01_data/prepare_atlas_nr1068.py
python scripts/01_data/fetch_atlas_uniprot_go_ec.py

# 2. Cross-modal CKA, traditional ML benchmark, compaction ablation, and 2D CNN (GPU recommended)
python scripts/02_benchmark/run_study1_full_atlas1068.py
python scripts/02_benchmark/benchmark_tabular_classifiers_1068.py
python scripts/02_benchmark/test_compaction_matrix.py
python scripts/02_benchmark/run_study1_cnn_aug_1068.py

# 3. Unsupervised K=5 motion taxonomy, replicate stability, and 300 ns ensemble enrichment
python scripts/03_taxonomy/analyze_k_taxonomy_1068.py
python scripts/03_taxonomy/analyze_k5_replicates_1068.py
python scripts/03_taxonomy/compare_3rep_ensemble_clustering_k5.py
python scripts/03_taxonomy/eval_motion_cluster_k5_1068.py

# 4. Regenerate publication figures (300 DPI)
python scripts/04_figures/generate_fig1_and_video.py
python scripts/04_figures/generate_paper1_figures.py
python scripts/04_figures/generate_fig4_cnn.py
```

---

## Generative AI Disclosure

During the preparation of this work, the authors used generative AI-assisted tools to improve the readability and English language style of the manuscript. All scientific hypotheses, methodological designs, software implementations, experimental validations (including unit testing and statistical verification), and conclusions were directed, critically reviewed, and verified by the authors, who take full responsibility for the content of the publication.

## License

Released under the [Apache License 2.0](LICENSE) — © 2026 **GTHAU**, Universidad Politécnica de Madrid.
