"""Generate publication-quality Figures 1, 2, 3, and 5 for Study 1 (Computers in Biology and Medicine).

Strictly follows UPM academic figure standards (GUIA_ESTILO_PAPERS_UPM.md):
  - Architecture diagrams: only software modules in boxes; external inputs/outputs unboxed in black text;
    orthogonal arrows only; dashed outer box for core framework in single-color shades; auxiliary modules
    in grayscale; all text black; real math notation; >= 10 pt fonts; zero overlaps.
  - Result plots: >= 10 pt legends/labels, clear colorblind-safe palettes, dashed chance/baseline lines,
    significance markers, 300 DPI.
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
FIG_DIR = STUDY_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = STUDY_DIR / "results"
ROOT = SCRIPT_DIR.parents[2] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Consistent color palette for the 5 motion regimes (colorblind-friendly)
C5_COLORS = ["#2B6CB0", "#38A169", "#D69E2E", "#DD6B20", "#C53030"]
C5_LABELS = [
    "C0: Rigid Core",
    "C1: Mild Terminal",
    "C2: Large Terminal",
    "C3: Inter-Domain Hinge",
    "C4: Extreme Collective",
]


def draw_box(ax, x, y, w, h, text, fc="#EBF3FA", ec="#2B547E", lw=1.3, fontsize=9.8, bold=True):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color="black",
        fontsize=fontsize, fontweight="bold" if bold else "normal",
        zorder=4, linespacing=1.22,
    )


def orth_arrow(ax, pts, label=None, label_pos=None, lw=1.3, color="black"):
    """Draw strictly orthogonal polyline ending with an arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, zorder=2)
    ax.annotate(
        "", xy=pts[-1], xytext=pts[-2],
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=2,
    )
    if label and label_pos:
        ax.text(label_pos[0], label_pos[1], label, ha="center", va="center", fontsize=9.0, color="black",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=5)


def make_fig1():
    """Figure 1: Four-View Analytical Framework & Unsupervised Motion Taxonomy Pipeline."""
    fig, ax = plt.subplots(figsize=(14.4, 6.4))
    ax.set_xlim(-0.4, 15.0)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    # External Inputs (NO BOXES, black text only)
    ax.text(0.85, 5.55, "Protein Sequence\n(ATLAS NR, N = 1,068)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="black")
    ax.text(0.85, 2.85, "MD Trajectories\n(R1–R3; 3×100 ns)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="black")
    ax.text(0.85, 0.85, "UniProt & Structural\nAnnotations\n(CATH, ECOD, SWORD,\nEC, GO)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="black")

    # Auxiliary Module 1: ESM-2 (grayscale)
    draw_box(ax, 2.65, 5.05, 2.35, 1.0, "Sequence Encoder\n(ESM-2 150M)", fc="#EFEFEF", ec="#555555")

    # Core Proposed Pipeline (Dashed outer box, single-color blue shades)
    core_rect = FancyBboxPatch(
        (2.48, 1.45), 6.80, 3.25,
        boxstyle="round,pad=0.12,rounding_size=0.18",
        facecolor="#F7FAFD", edgecolor="#2B547E", linewidth=1.6, linestyle="--", zorder=1,
    )
    ax.add_patch(core_rect)
    ax.text(5.88, 4.50, "Reference-Free Distance Matrix & Motion Analysis Pipeline",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color="black", zorder=4)

    draw_box(ax, 2.70, 2.20, 2.25, 1.35,
             "Pairwise Distance\nTensor Module\n" + r"$D_{ij}(t) \in \mathbb{R}^{T \times L \times L}$",
             fc="#E3EFFA", ec="#2B547E")

    draw_box(ax, 5.70, 3.22, 3.40, 0.98,
             "Static Geometry & Pure Dynamics\n" + r"$\bar{D}_{ij},\ \sigma_{ij},\ \Delta D(t)\ \mathrm{LPF},\ \mathrm{PCA},\ \mathrm{DCCM}$",
             fc="#D1E5F7", ec="#2B547E", fontsize=9.2)

    draw_box(ax, 5.70, 1.72, 3.40, 1.08,
             "2D Multi-Resolution CNN\n& Physical Data Augmentation\n" + r"$(256 \rightarrow 32,\ \mathrm{R1\text{–}R3},\ \mathrm{NC\text{-}Flip},\ \mathrm{Warp})$",
             fc="#BFD9F2", ec="#2B547E", fontsize=9.1)

    # Auxiliary Downstream Analysis Modules (grayscale)
    draw_box(ax, 10.25, 5.05, 2.20, 1.0, "Cross-Modal\nAlignment & CV\n(CKA, 10-Fold)", fc="#EFEFEF", ec="#555555", fontsize=9.4)
    draw_box(ax, 10.25, 3.22, 2.20, 0.98, "Unsupervised\nMotion Taxonomy\n" + r"($K=5$, 300 ns)", fc="#E4E4E4", ec="#555555", fontsize=9.4)
    draw_box(ax, 10.25, 1.72, 2.20, 1.08, "Multi-View\nClassification &\nAblation", fc="#EFEFEF", ec="#555555", fontsize=9.4)

    # External Outputs (NO BOXES, black text only)
    ax.text(13.90, 5.55, "Cross-Modal\nCoupling Matrix\n(CKA & F1/AUC)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="black")
    ax.text(13.90, 3.71, "5 Motion Regimes\n& Replicate\nReproducibility", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="black")
    ax.text(13.90, 2.26, "Structure & Function\nPredictions\n(GO / EC Enrichment)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="black")

    # Strictly Orthogonal Arrows
    orth_arrow(ax, [(2.05, 5.55), (2.65, 5.55)], "1D", (2.33, 5.78))
    orth_arrow(ax, [(5.00, 5.55), (10.25, 5.55)], r"1D ($\mathbb{R}^{1280}$)", (7.62, 5.80))

    orth_arrow(ax, [(2.05, 2.85), (2.70, 2.85)], "3D", (2.33, 3.08))

    orth_arrow(ax, [(4.95, 3.15), (5.32, 3.15), (5.32, 3.71), (5.70, 3.71)], "2D", (5.32, 3.94))
    orth_arrow(ax, [(4.95, 2.55), (5.32, 2.55), (5.32, 2.26), (5.70, 2.26)], "2D", (5.32, 2.00))

    orth_arrow(ax, [(9.10, 3.71), (10.25, 3.71)], r"$\mathbf{s}\in\mathbb{R}^{16}$", (9.75, 3.98))
    orth_arrow(ax, [(9.75, 3.71), (9.75, 5.25), (10.25, 5.25)])

    orth_arrow(ax, [(9.10, 2.26), (10.25, 2.26)], "2D", (9.75, 2.50))

    orth_arrow(ax, [(2.05, 0.85), (11.35, 0.85), (11.35, 1.72)], "Labels (GO / EC / CATH / SWORD)", (6.70, 1.08))

    orth_arrow(ax, [(12.45, 5.55), (12.92, 5.55)])
    orth_arrow(ax, [(12.45, 3.71), (12.92, 3.71)])
    orth_arrow(ax, [(12.45, 2.26), (12.92, 2.26)])

    out = FIG_DIR / "fig1_framework_architecture.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2():
    """Figure 2: Reference-Free Distance Matrix Anatomy of 5 Representative Proteins (3RepMean K=5)."""
    manifest = json.loads((CACHE_DIR / "manifest_nr1068.json").read_text(encoding="utf-8"))
    blob = np.load(CACHE_DIR / "sig16_r123_nr1068.npz", allow_pickle=True)
    S1, S2, S3 = blob["S1"], blob["S2"], blob["S3"]
    S_mean = (S1 + S2 + S3) / 3.0

    sc = StandardScaler().fit(S_mean)
    Sms = sc.transform(S_mean)
    km = KMeans(n_clusters=5, n_init=50, random_state=42).fit(Sms)
    raw = km.labels_
    rmsf = np.expm1(S_mean[:, 0])
    order = np.argsort([float(np.mean(rmsf[raw == c])) for c in range(5)])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    lbl = np.array([remap[int(c)] for c in raw])

    # Pick one clean representative near each centroid with 80 <= L <= 220
    reps = []
    for c in range(5):
        orig_c = int(order[c])
        centroid = km.cluster_centers_[orig_c]
        cands = [i for i in range(len(manifest)) if lbl[i] == c and 80 <= len(manifest[i]["sequence"]) <= 220]
        best_i = min(cands, key=lambda i: float(np.linalg.norm(Sms[i] - centroid)))
        reps.append((c, best_i, manifest[best_i]["pid"], len(manifest[best_i]["sequence"])))

    fig, axes = plt.subplots(3, 5, figsize=(13.5, 7.8), constrained_layout=True)
    row_titles = [
        r"Static Mean Distance $\bar{D}_{ij}$ (Å)",
        r"Dynamic Fluctuation $\sigma_{ij}$ (Å)",
        r"Directional Correlation $\mathrm{DCCM}_{ij}$",
    ]

    im0 = im1 = im2 = None
    for col, (c, idx, pid, n_res) in enumerate(reps):
        npz = np.load(CACHE_DIR / f"{pid}.npz")
        xyz = npz["xyz_r1"][::2].astype(np.float32)
        D = np.linalg.norm(xyz[:, :, None, :] - xyz[:, None, :, :], axis=-1)
        Dm = D.mean(axis=0)
        Ds = D.std(axis=0)
        np.fill_diagonal(Dm, 0.0)
        np.fill_diagonal(Ds, 0.0)
        diff = xyz - xyz.mean(axis=0, keepdims=True)
        norms = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=0)) + 1e-12
        dccm = np.clip((np.einsum("tik,tjk->ij", diff, diff) / xyz.shape[0]) / np.outer(norms, norms), -1.0, 1.0)

        rmsf_val = float(np.expm1(S_mean[idx, 0]))
        hinge_val = float(S_mean[idx, 6])

        im0 = axes[0, col].imshow(Dm, cmap="viridis", vmin=0, vmax=45, origin="upper")
        im1 = axes[1, col].imshow(Ds, cmap="inferno", vmin=0, vmax=6.0, origin="upper")
        im2 = axes[2, col].imshow(dccm, cmap="RdBu_r", vmin=-1.0, vmax=1.0, origin="upper")

        axes[0, col].set_title(
            f"{C5_LABELS[c]}\n{pid} (L={n_res})\nRMSF={rmsf_val:.2f} Å, Hinge={hinge_val:.2f}",
            fontsize=9.6, fontweight="bold", color="black", pad=6,
        )
        for r in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            if col == 0:
                axes[r, col].set_ylabel(row_titles[r], fontsize=10.0, fontweight="bold", color="black")

    fig.colorbar(im0, ax=axes[0, :], shrink=0.82, pad=0.015, label="Å")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.82, pad=0.015, label="Å")
    fig.colorbar(im2, ax=axes[2, :], shrink=0.82, pad=0.015, label="r")

    out = FIG_DIR / "fig2_archetypes_matrices.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out} (reps={[r[2] for r in reps]})")


def make_fig3():
    """Figure 3: Cross-Modal Linear CKA Matrix & 10-Fold CV Predictability Across Structure, Function, and Dynamics."""
    d_main = json.loads((RES_DIR / "study1_atlas1068_results.json").read_text(encoding="utf-8"))
    d_k5 = json.loads((RES_DIR / "study1_k5_prediction.json").read_text(encoding="utf-8"))
    cka = d_main["cka"]

    # Build symmetric 5x5 CKA matrix
    labels_cka = ["Sequence\n(ESM-2)", "Static\n" + r"($\bar{D}_{ij}$)", "Dynamics\n(R1)", "Dynamics\n(R2)", "Function\n(GO-MF)"]
    M = np.eye(5)
    pairs = {
        (0, 1): cka["Seq_vs_Static"],
        (0, 2): cka["Seq_vs_DynR1"],
        (0, 3): cka["Seq_vs_DynR1"],
        (0, 4): cka["Seq_vs_GO"],
        (1, 2): cka["Static_vs_DynR1"],
        (1, 3): cka["Static_vs_DynR1"],
        (1, 4): cka["Static_vs_GO"],
        (2, 3): cka["DynR1_vs_DynR2"],
        (2, 4): cka["DynR1_vs_GO"],
        (3, 4): cka["DynR1_vs_GO"],
    }
    for (i, j), v in pairs.items():
        M[i, j] = M[j, i] = v

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.55]}, constrained_layout=True)

    # Panel A: CKA Heatmap
    im = ax1.imshow(M, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.set_xticklabels(labels_cka, fontsize=9.5, color="black")
    ax1.set_yticklabels(labels_cka, fontsize=9.5, color="black")
    ax1.set_title("(a) Direct Representation Alignment (Linear CKA)", fontsize=11.0, fontweight="bold", color="black", pad=10)
    for i in range(5):
        for j in range(5):
            val = M[i, j]
            txt = "1.00" if i == j else f"{val:.3f}"
            ax1.text(j, i, txt, ha="center", va="center",
                     color="white" if val > 0.55 else "black",
                     fontsize=9.8, fontweight="bold" if (i != j and val > 0.14) else "normal")
    fig.colorbar(im, ax=ax1, shrink=0.78, label="Linear CKA")

    # Panel B: 10-Fold CV Grouped Bar Plot
    tasks_cfg = [
        ("SWORD\n(AUC)", d_main["tasks_10fold_5seeds"]["SWORD_binary"]["views"]),
        ("CATH\n(F1)", d_main["tasks_10fold_5seeds"]["CATH_3class"]["views"]),
        ("ECOD\n(F1)", d_main["tasks_10fold_5seeds"]["ECOD_top8"]["views"]),
        ("Enzyme\n(AUC)", d_main["tasks_10fold_5seeds"]["Enzyme_binary"]["views"]),
        ("GO: ATP\n(AUC)", d_main["tasks_10fold_5seeds"]["GO_ATP_binding"]["views"]),
        ("GO: DNA\n(AUC)", d_main["tasks_10fold_5seeds"]["GO_DNA_binding"]["views"]),
        ("Motion K=5\n(F1)", d_k5["MotionCluster_5class_3RepMean"]["views"]),
    ]

    view_keys = ["Sequence (ESM-2)", "Static (D_bar)", "Pure Dynamics (R1)", "All Fusion (Vid+ESM2)"]
    view_lbls = ["Sequence (ESM-2)", r"Static ($\bar{D}_{ij}$)", "Pure Dynamics (R1)", "All Fusion"]
    view_cols = ["#4A5568", "#2B6CB0", "#DD6B20", "#2F855A"]

    x = np.arange(len(tasks_cfg))
    w = 0.19
    for vi, (vk, vl, vc) in enumerate(zip(view_keys, view_lbls, view_cols)):
        means, sds = [], []
        for _, vdict in tasks_cfg:
            if vk in vdict:
                means.append(vdict[vk]["mean"])
                sds.append(vdict[vk]["sd"])
            else:
                means.append(np.nan)
                sds.append(0.0)
        offset = (vi - 1.5) * w
        bars = ax2.bar(x + offset, means, width=w, yerr=sds, capsize=2.5, label=vl, color=vc, edgecolor="black", linewidth=0.5)

    # Dashed Random-Label Chance markers per task
    for ti, (_, vdict) in enumerate(tasks_cfg):
        ch = float(np.mean([m["chance"] for m in vdict.values()]))
        ax2.plot([ti - 0.40, ti + 0.40], [ch, ch], linestyle="--", color="#C53030", linewidth=1.3,
                 label="Random-Label Chance" if ti == 0 else None)

    ax2.set_xticks(x)
    ax2.set_xticklabels([t[0] for t in tasks_cfg], fontsize=9.5, color="black")
    ax2.set_ylim(0.0, 1.10)
    ax2.set_ylabel("10-Fold CV Score (ROC-AUC or Macro-F1)", fontsize=10.2, color="black")
    ax2.set_title("(b) Cross-Modal Predictability (10-Fold Stratified CV, 5 Seeds)", fontsize=11.0, fontweight="bold", color="black", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True, fontsize=9.2)

    # Vertical separators between Structure | Function | Dynamics target blocks
    ax2.axvline(2.5, color="#888888", linestyle="-.", linewidth=0.9, alpha=0.7)
    ax2.axvline(5.5, color="#888888", linestyle="-.", linewidth=0.9, alpha=0.7)
    ax2.text(1.0, 1.06, "Structure Targets", ha="center", va="top", fontsize=9.4, fontweight="bold", color="black")
    ax2.text(4.0, 1.06, "Function Targets", ha="center", va="top", fontsize=9.4, fontweight="bold", color="black")
    ax2.text(6.0, 1.06, "Motion", ha="center", va="top", fontsize=9.4, fontweight="bold", color="black")

    out = FIG_DIR / "fig3_crossmodal_matrix_cka.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5():
    """Figure 5: Unsupervised Motion Taxonomy (K=5, 300 ns Ensemble), Replicate Confusion Matrix, K-Selection & GO/EC Enrichment."""
    d_k = json.loads((RES_DIR / "study1_k_taxonomy_comparison.json").read_text(encoding="utf-8"))
    d_rep = json.loads((RES_DIR / "study1_k5_replicates.json").read_text(encoding="utf-8"))
    d_ens = json.loads((RES_DIR / "study1_k5_3rep_ensemble.json").read_text(encoding="utf-8"))

    blob = np.load(CACHE_DIR / "sig16_r123_nr1068.npz", allow_pickle=True)
    S_mean = (blob["S1"] + blob["S2"] + blob["S3"]) / 3.0
    Sms = StandardScaler().fit_transform(S_mean)
    km = KMeans(n_clusters=5, n_init=50, random_state=42).fit(Sms)
    raw = km.labels_
    rmsf = np.expm1(S_mean[:, 0])
    order = np.argsort([float(np.mean(rmsf[raw == c])) for c in range(5)])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    lbl = np.array([remap[int(c)] for c in raw])
    Z = PCA(n_components=2, random_state=42).fit_transform(Sms)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), constrained_layout=True)

    # Panel A: 2D PCA Motion Landscape (K=5, 3RepMean)
    ax = axes[0, 0]
    for c in range(5):
        m = lbl == c
        ax.scatter(Z[m, 0], Z[m, 1], s=18, alpha=0.72, color=C5_COLORS[c], label=f"{C5_LABELS[c]} (N={m.sum()})", edgecolors="none")
        cx, cy = Z[m, 0].mean(), Z[m, 1].mean()
        ax.scatter([cx], [cy], s=110, color=C5_COLORS[c], edgecolors="black", linewidth=1.4, marker="D", zorder=5)
    ax.set_xlabel("Motion Space PC1 (Amplitude & Collectivity)")
    ax.set_ylabel("Motion Space PC2 (Internal Hinge vs. Terminal)")
    ax.set_title("(a) 2D Motion Taxonomy Map (K = 5, 3-Replicate 300 ns)", fontweight="bold", color="black")
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.grid(linestyle=":", alpha=0.4)

    # Panel B: Cross-Replicate Confusion Matrix (R1 -> R2, K=5)
    ax = axes[0, 1]
    cm = np.array(d_rep["projection_metrics"]["R1_vs_R2"]["cm"], dtype=float)
    cm_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_pct, cmap="YlGnBu", vmin=0, vmax=80)
    short_lbl = ["C0\nRigid", "C1\nMildT", "C2\nIntDom", "C3\nLrgT", "C4\nExtrm"]
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(short_lbl, fontsize=9.5)
    ax.set_yticklabels(short_lbl, fontsize=9.5)
    ax.set_xlabel("Replicate R2 Projected Cluster")
    ax.set_ylabel("Replicate R1 Fitted Cluster")
    ax.set_title("(b) Cross-Replicate Reproducibility Matrix (R1 → R2, K = 5)", fontweight="bold", color="black")
    for i in range(5):
        for j in range(5):
            v = cm_pct[i, j]
            ax.text(j, i, f"{v:.0f}%\n({int(cm[i, j])})", ha="center", va="center",
                    color="white" if v > 42 else "black", fontsize=8.8, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, shrink=0.82, label="Row %")

    # Panel C: K-Selection Curve (Silhouette & Replicate ARI)
    ax = axes[1, 0]
    ks = [r["k"] for r in d_k["summary"]]
    sils = [r["silhouette"] for r in d_k["summary"]]
    aris = [r["rep_ari"] for r in d_k["summary"]]
    l1, = ax.plot(ks, sils, "-o", color="#2B6CB0", linewidth=2.2, markersize=7, label="Silhouette Score (left)")
    ax.axvline(5, color="#C53030", linestyle="--", linewidth=1.6, label="Selected Elbow (K = 5)")
    ax.set_xlabel("Number of Motion Clusters (K)")
    ax.set_ylabel("Silhouette Score", color="#2B6CB0", fontweight="bold")
    ax.set_xticks(ks)
    ax.set_ylim(0.15, 0.38)
    ax.grid(linestyle=":", alpha=0.45)

    ax_r = ax.twinx()
    l2, = ax_r.plot(ks, aris, "--s", color="#DD6B20", linewidth=2.2, markersize=6.5, label="Cross-Replicate ARI (right)")
    ax_r.set_ylabel("Mean R1/R2/R3 ARI", color="#DD6B20", fontweight="bold")
    ax_r.set_ylim(0.20, 0.50)

    lines_all = [l1, l2, ax.lines[1]]
    ax.legend(lines_all, [l.get_label() for l in lines_all], loc="upper right", fontsize=9.2, frameon=True)
    ax.set_title("(c) Cluster Number Selection (Internal Quality & Stability)", fontweight="bold", color="black")

    # Panel D: Significant Functional Enrichments (3-Rep Ensemble, FDR < 0.10)
    ax = axes[1, 1]
    enr = sorted(d_ens["enrichment_3rep_mean_fdr10"], key=lambda x: x["odds"])
    term_labels = []
    odds_vals = []
    bar_cols = []
    q_labels = []
    for e in enr:
        t = e["term"].replace("negative regulation of transcription by RNA polymerase II", "Neg. reg. RNA Pol II transc.")
        t = t.replace("regulation of DNA-templated transcription", "Reg. DNA-templated transc.")
        t = t.replace("EC3_Hydrolases", "EC3: Hydrolases")
        term_labels.append(f"[C{e['cluster']}] {t}")
        odds_vals.append(e["odds"])
        bar_cols.append(C5_COLORS[e["cluster"]])
        q_labels.append(f"{e['odds']:.2f}× (q={e['q_fdr']:.3f})")

    y_pos = np.arange(len(term_labels))
    ax.barh(y_pos, odds_vals, color=bar_cols, edgecolor="black", linewidth=0.6, height=0.62)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.1, label="Null Enrichment (Odds = 1.0)")
    for yi, (ov, ql) in enumerate(zip(odds_vals, q_labels)):
        ax.text(ov + 0.15, yi, ql, va="center", ha="left", fontsize=9.0, color="black", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(term_labels, fontsize=9.2, color="black")
    ax.set_xlim(0, max(odds_vals) + 4.0)
    ax.set_xlabel("Enrichment Odds Ratio (Fisher Exact, BH-FDR q < 0.10)")
    ax.set_title("(d) Functional & Subcellular Enrichment (K = 5, 300 ns)", fontweight="bold", color="black")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    out = FIG_DIR / "fig5_motion_taxonomy_k5.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig5()
