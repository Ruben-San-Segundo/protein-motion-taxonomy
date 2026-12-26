"""Generate updated Figure 1 (clean conceptual labels + Proposed vs. Reused SOTA color legend)
and new Figure 2 (temporal sequence of 5 video frames of live distance fluctuations Delta D_ij(t)).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = STUDY_DIR / "figures"
CACHE_DIR = STUDY_DIR.parents[1] / "caid_baseline" / "data" / "atlas" / "nr1068_cache"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def draw_box(ax, x, y, w, h, text, fc="#E3EFFA", ec="#2B547E", lw=1.35, fontsize=9.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color="black",
        fontsize=fontsize, fontweight="bold",
        zorder=4, linespacing=1.22,
    )


def orth_line(ax, pts, lw=2.0, color="black"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=2)


def orth_arrow(ax, pts, label=None, label_pos=None, lw=2.0, color="black", head_len=0.62, head_wid=0.36):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, zorder=2)
    ax.annotate(
        "", xy=pts[-1], xytext=pts[-2],
        arrowprops=dict(arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=2,
    )
    if label and label_pos:
        ax.text(
            label_pos[0], label_pos[1], label,
            ha="center", va="center", fontsize=8.9, color="black",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
            zorder=5,
        )


def make_fig1_clean():
    """Figure 1: Clean, high-level architecture around the 3 contributions with concise outputs:
      - Contribution 1: Distance Video & Features
      - Contribution 2: Cross-Modal Benchmark -> Classification Benchmark
      - Contribution 3: Motion Taxonomy -> Motion Taxonomy Proposal
    Proposed modules in blue; reused SOTA / standard ML tools in grayscale.
    """
    fig, ax = plt.subplots(figsize=(14.2, 7.2))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-0.55, 7.7)
    ax.axis("off")

    # External Inputs (left, unboxed black text)
    ax.text(0.85, 6.40, "Amino Acid\nSequences\n(N = 1,068)", ha="center", va="center",
            fontsize=9.9, fontweight="bold", color="black")
    ax.text(0.85, 4.25, "MD Trajectories\n(3 × 100 ns)", ha="center", va="center",
            fontsize=9.9, fontweight="bold", color="black")
    ax.text(0.85, 0.90, "Structural &\nFunctional Labels\n(CATH, SWORD,\nEC, GO)", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="black")

    # Reused SOTA Baseline Encoder (top-left, grayscale)
    draw_box(ax, 2.55, 5.90, 2.85, 1.00, "ESM-2 Language Model\n(Baseline, SOTA)", fc="#EAEAEA", ec="#555555", fontsize=9.5)

    # --- CONTRIBUTION 1: Distance Video & Features (blue dashed group) ---
    c1_rect = FancyBboxPatch(
        (2.40, 1.55), 3.15, 3.98,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        facecolor="#F7FAFD", edgecolor="#2B547E", linewidth=1.6, linestyle="--", zorder=1,
    )
    ax.add_patch(c1_rect)
    ax.text(3.98, 5.32, "Contribution 1:\nDistance Video & Features", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="black", zorder=4)

    draw_box(ax, 2.60, 3.65, 2.75, 1.22,
             "Pairwise Distance\nVideo Builder\n" + r"$D_{ij}(t) \in \mathbb{R}^{T \times L \times L}$",
             fc="#E3EFFA", ec="#2B547E", fontsize=9.3)
    draw_box(ax, 2.60, 1.80, 2.75, 1.30,
             "Static & Dynamic\nFeature Extraction\n" + r"($\bar{D}_{ij},\ \sigma_{ij},\ E_{\mathrm{LPF}},\ \mathbf{s}$)",
             fc="#D1E5F7", ec="#2B547E", fontsize=9.2)

    # --- CONTRIBUTION 2: Cross-Modal Benchmark (top-right dashed group) ---
    c2_rect = FancyBboxPatch(
        (6.65, 3.85), 3.65, 3.45,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.4, linestyle="--", zorder=1,
    )
    ax.add_patch(c2_rect)
    ax.text(8.48, 7.04, "Contribution 2: Cross-Modal Benchmark",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="black", zorder=4)

    draw_box(ax, 6.90, 5.60, 3.15, 1.10,
             "Traditional ML Algorithms\n(LR, SVM-RBF, RF, MLP)\n& Linear CKA",
             fc="#EAEAEA", ec="#555555", fontsize=9.1)
    draw_box(ax, 6.90, 4.10, 3.15, 1.12,
             "Multi-Resolution 2D CNN\n& Physical Augmentation\n(32²–256²)",
             fc="#BFD9F2", ec="#2B547E", fontsize=9.1)

    # --- CONTRIBUTION 3: Motion Taxonomy (bottom-right dashed group) ---
    c3_rect = FancyBboxPatch(
        (6.65, 1.55), 3.65, 1.98,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        facecolor="#F7FAFD", edgecolor="#2B547E", linewidth=1.6, linestyle="--", zorder=1,
    )
    ax.add_patch(c3_rect)
    ax.text(8.48, 3.28, "Contribution 3: Motion Taxonomy",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="black", zorder=4)

    draw_box(ax, 6.90, 1.82, 3.15, 1.15,
             "Unsupervised Motion\nClustering\n(K = 5, 300 ns, R1–R3)",
             fc="#D1E5F7", ec="#2B547E", fontsize=9.2)

    # External Outputs (right, unboxed black text)
    ax.text(12.85, 5.42, "Classification Benchmark\n(10-Fold CV vs. ESM-2 Baseline;\nStructure, Function & Motion)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="black", linespacing=1.28)
    ax.text(12.85, 2.40, "Motion Taxonomy Proposal\n(5 Regimes, R1–R3 Stability &\nGO / EC Enrichment)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="black", linespacing=1.28)

    # --- Strictly Orthogonal Arrows ---
    orth_arrow(ax, [(1.78, 6.40), (2.55, 6.40)], "1D", (2.16, 6.64))
    orth_arrow(ax, [(5.40, 6.40), (6.90, 6.40)], "1D", (6.05, 6.64))

    orth_arrow(ax, [(1.78, 4.25), (2.60, 4.25)], "3D", (2.04, 4.50))
    orth_arrow(ax, [(3.98, 3.65), (3.98, 3.10)])

    orth_arrow(ax, [(5.35, 4.45), (6.90, 4.45)], "2D", (5.83, 4.70))

    orth_arrow(ax, [(5.35, 2.40), (6.90, 2.40)], r"$\mathbf{s}\in\mathbb{R}^{16}$", (5.97, 2.10))
    orth_arrow(ax, [(6.02, 2.40), (6.02, 5.95), (6.90, 5.95)])

    # Contribution 2 -> Classification Benchmark (plain merge line from Multi-Res 2D CNN)
    orth_arrow(ax, [(10.05, 6.15), (10.55, 6.15), (10.55, 5.42), (11.02, 5.42)])
    orth_line(ax, [(10.05, 4.66), (10.55, 4.66), (10.55, 5.42)])

    # Contribution 3 -> Motion Taxonomy Proposal
    orth_arrow(ax, [(10.05, 2.40), (11.02, 2.40)])

    # Ground-truth Labels -> Contribution 2 & Contribution 3 modules (thinner supervision arrows)
    orth_arrow(ax, [(1.95, 0.90), (8.48, 0.90), (8.48, 1.45)],
               "Ground-Truth Structural & Functional Labels", (4.05, 1.12),
               lw=1.0, color="#333333", head_len=0.45, head_wid=0.26)
    orth_arrow(ax, [(6.30, 0.90), (6.30, 5.40), (6.55, 5.40)],
               lw=1.0, color="#333333", head_len=0.45, head_wid=0.26)

    # Explicit Color Legend at bottom
    leg_blue = FancyBboxPatch((2.60, -0.32), 0.42, 0.28, boxstyle="round,pad=0.02,rounding_size=0.05",
                              facecolor="#D1E5F7", edgecolor="#2B547E", linewidth=1.3)
    ax.add_patch(leg_blue)
    ax.text(3.15, -0.18, "Proposed Modules (This Work)", va="center", ha="left", fontsize=9.6, fontweight="bold", color="black")

    leg_gray = FancyBboxPatch((7.30, -0.32), 0.42, 0.28, boxstyle="round,pad=0.02,rounding_size=0.05",
                              facecolor="#EAEAEA", edgecolor="#555555", linewidth=1.3)
    ax.add_patch(leg_gray)
    ax.text(7.85, -0.18, "Reused SOTA / Standard ML Tools", va="center", ha="left", fontsize=9.6, fontweight="bold", color="black")

    out = FIG_DIR / "fig1_framework_architecture.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_video_frames():
    """Figure 2: Contrastive 3-row temporal video sequence (0, 25, 50, 75, 100 ns):
      Row 0: Rigid Core (2nuk_A, C0) — raw Delta D_ij(t) in Angstroms (±8 A)
      Row 1: Inter-Domain Hinge (4fhr_B, C4) — raw Delta D_ij(t) in Angstroms (±8 A)
      Row 2: Inter-Domain Hinge (4fhr_B, C4) — Flory-normalized compaction change
             Delta F_ij^(0.5)(t) = -Delta D_ij(t) / (|j - i|^0.5 * 3.80 A)
    """
    specs = [
        ("2nuk_A", "Rigid Core (2nuk_A, C0)\nRaw $\\Delta D_{ij}(t)$", "raw"),
        ("4fhr_B", "Hinge (4fhr_B, C4)\nRaw $\\Delta D_{ij}(t)$", "raw"),
        ("4fhr_B", "Hinge (4fhr_B, C4)\nNormalized $\\Delta F_{ij}^{(0.5)}(t)$", "norm"),
    ]
    frame_idxs = [0, 25, 50, 75, 100]
    vmax_d = 8.0   # Shared physical scale [-8, +8] Angstrom
    vmax_f = 0.20  # Dimensionless Flory-normalized compaction change [-0.20, +0.20]
    d0 = 3.80

    fig, axes = plt.subplots(3, 5, figsize=(13.8, 8.15), constrained_layout=True)
    im_raw = None
    im_norm = None
    cache = {}

    for row, (pid, row_label, mode) in enumerate(specs):
        if pid not in cache:
            blob = np.load(CACHE_DIR / f"{pid}.npz")
            xyz = blob["xyz_r1"].astype(np.float32)  # (101, L, 3), 1 ns per frame
            _, L, _ = xyz.shape
            xyz_v = xyz[::2]
            D_all = np.linalg.norm(xyz_v[:, :, None, :] - xyz_v[:, None, :, :], axis=-1)
            D_mean = D_all.mean(axis=0)
            idx = np.arange(L, dtype=np.float32)
            sep = np.abs(idx[:, None] - idx[None, :])
            denom_flory = np.where(sep > 0, (np.maximum(sep, 1.0) ** 0.5) * d0, 1.0)
            cache[pid] = (xyz, L, D_mean, sep, denom_flory)
        xyz, L, D_mean, sep, denom_flory = cache[pid]

        for col, f_idx in enumerate(frame_idxs):
            xyz_f = xyz[f_idx]
            Df = np.linalg.norm(xyz_f[:, None, :] - xyz_f[None, :, :], axis=-1)
            dD = Df - D_mean
            if mode == "raw":
                im_raw = axes[row, col].imshow(dD, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, origin="upper")
            else:
                dF = np.where(sep > 0, -dD / denom_flory, 0.0)
                # RdBu maps negative Delta F (opening, Delta D > 0) to red and positive (compaction) to blue
                im_norm = axes[row, col].imshow(dF, cmap="RdBu", vmin=-vmax_f, vmax=vmax_f, origin="upper")

            if row == 0:
                axes[row, col].set_title(f"Frame t = {f_idx} ns", fontsize=10.5, fontweight="bold", color="black", pad=6)
            axes[row, col].set_xticks([0, L // 2, L - 1])
            axes[row, col].set_xticklabels(["1", str(L // 2), str(L)], fontsize=8.6)
            if col == 0:
                axes[row, col].set_yticks([0, L // 2, L - 1])
                axes[row, col].set_yticklabels(["1", str(L // 2), str(L)], fontsize=8.6)
                axes[row, col].set_ylabel(f"{row_label}\n(L = {L})\nResidue i", fontsize=9.2, fontweight="bold", color="black")
            else:
                axes[row, col].set_yticks([])
            if row == 2:
                axes[row, col].set_xlabel("Residue j", fontsize=9.2, color="black")

    cbar_raw = fig.colorbar(im_raw, ax=axes[0:2, :], shrink=0.90, pad=0.015)
    cbar_raw.set_label(r"Raw $\Delta D_{ij}(t) = D_{ij}(t) - \bar{D}_{ij}$ (Å)", fontsize=9.8, color="black")

    cbar_norm = fig.colorbar(im_norm, ax=axes[2, :], shrink=0.92, pad=0.015)
    cbar_norm.set_label(r"Normalized $\Delta F_{ij}^{(0.5)}(t)$ (Red = opening)", fontsize=9.2, color="black")

    fig.suptitle(
        r"Pairwise Distance Video Contrast: Raw $\Delta D_{ij}(t)$ vs. Flory-Normalized Compaction $\Delta F_{ij}^{(0.5)}(t)$ (Replicate R1)",
        fontsize=11.3, fontweight="bold", color="black", y=1.02,
    )

    out = FIG_DIR / "fig2_video_frames.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out} (3-row contrast: 2nuk_A raw, 4fhr_B raw, 4fhr_B normalized compaction)")


if __name__ == "__main__":
    make_fig1_clean()
    make_fig2_video_frames()
