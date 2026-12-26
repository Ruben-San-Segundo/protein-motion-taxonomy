"""Generate Figure 4: 2D CNN Resolution Ablation (256 -> 32) and 4-Regime Physical Augmentation Ablation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
RES_DIR = STUDY_DIR / "results"
FIG_DIR = STUDY_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def main():
    d_cnn = json.loads((RES_DIR / "study1_cnn_res_aug_1068_results.json").read_text(encoding="utf-8"))
    d_ref = json.loads((RES_DIR / "study1_atlas1068_results.json").read_text(encoding="utf-8"))["tasks_10fold_5seeds"]

    res_list = [32, 64, 128, 256]
    x_pos = np.arange(len(res_list))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), constrained_layout=True)

    # Top row + bottom-left: Resolution curves for SWORD, CATH, Enzyme
    panels = [
        (axes[0, 0], "SWORD_binary", "(a) SWORD Multi-Domain (ROC-AUC)", "ROC-AUC", (0.87, 0.978)),
        (axes[0, 1], "CATH_3class", "(b) CATH Structural Class (Macro-F1)", "Macro-F1", (0.52, 0.825)),
        (axes[1, 0], "Enzyme_binary", "(c) Enzyme vs. Non-Enzyme (ROC-AUC)", "ROC-AUC", (0.67, 0.810)),
    ]

    for ax, tname, title, ylabel, ylim in panels:
        td = d_cnn["resolution_ablation"][tname]
        dyn_no = [td["CNN_Pure_Dynamics"][str(r)]["NoAug"]["score"] for r in res_list]
        dyn_au = [td["CNN_Pure_Dynamics"][str(r)]["AllAug_TTA"]["score"] for r in res_list]
        vid_no = [td["CNN_Full_Video"][str(r)]["NoAug"]["score"] for r in res_list]
        vid_au = [td["CNN_Full_Video"][str(r)]["AllAug_TTA"]["score"] for r in res_list]

        ax.plot(x_pos, dyn_no, "--o", color="#DD6B20", linewidth=1.8, markersize=6, alpha=0.80, label="Pure Dynamics (NoAug)")
        ax.plot(x_pos, dyn_au, "-o", color="#DD6B20", linewidth=2.4, markersize=7, label="Pure Dynamics (+AllAug +TTA)")
        ax.plot(x_pos, vid_no, "--s", color="#2B6CB0", linewidth=1.8, markersize=6, alpha=0.80, label="Full Video + Comp. (NoAug)")
        ax.plot(x_pos, vid_au, "-s", color="#2B6CB0", linewidth=2.4, markersize=7, label="Full Video + Comp. (+AllAug +TTA)")

        # Reference horizontal baselines (tabular LogReg & ESM-2)
        ref_dyn = d_ref[tname]["views"]["Pure Dynamics (R1)"]["mean"]
        ref_esm = d_ref[tname]["views"]["Sequence (ESM-2)"]["mean"]
        ax.axhline(ref_dyn, color="#8C4A19", linestyle=":", linewidth=1.5, label=f"LogReg Pure Dyn ({ref_dyn:.3f})")
        ax.axhline(ref_esm, color="#4A5568", linestyle="-.", linewidth=1.4, label=f"Sequence ESM-2 ({ref_esm:.3f})")

        # Annotate best CNN point
        best_v = max(vid_au)
        best_i = vid_au.index(best_v)
        ax.annotate(
            f"{best_v:.4f}", xy=(x_pos[best_i], best_v),
            xytext=(x_pos[best_i] - 0.18, best_v + (ylim[1] - ylim[0]) * 0.055),
            fontsize=9.2, fontweight="bold", color="black",
            arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
        )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{r}×{r}" for r in res_list])
        ax.set_xlabel("Input Pairwise Distance Matrix Resolution")
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        ax.set_title(title, fontweight="bold", color="black")
        ax.grid(linestyle=":", alpha=0.45)
        ax.legend(loc="lower right", fontsize=8.4, ncol=2, frameon=True)

    # Panel (d): 4-Regime Augmentation Ablation @ 64x64 (Full Video & Pure Dynamics on SWORD, CATH, Enzyme)
    ax = axes[1, 1]
    regimes = ["NoAug (1x)", "+RealReplicas (3x)", "+GeoAug +TTA (6x)", "+All_Aug +TTA (8x)"]
    reg_short = ["NoAug\n(1×)", "+RealReps\n(3×)", "+GeoAug+TTA\n(6×)", "+AllAug+TTA\n(8×)"]
    reg_cols = ["#A0AEC0", "#63B3ED", "#F6AD55", "#2F855A"]

    task_specs = [
        ("SWORD\n(Pure Dyn)", "SWORD_binary", "CNN_Pure_Dynamics"),
        ("SWORD\n(Full Vid)", "SWORD_binary", "CNN_Full_Video"),
        ("CATH\n(Pure Dyn)", "CATH_3class", "CNN_Pure_Dynamics"),
        ("CATH\n(Full Vid)", "CATH_3class", "CNN_Full_Video"),
        ("Enzyme\n(Pure Dyn)", "Enzyme_binary", "CNN_Pure_Dynamics"),
        ("Enzyme\n(Full Vid)", "Enzyme_binary", "CNN_Full_Video"),
    ]
    xg = np.arange(len(task_specs))
    w = 0.19
    for ri, (rk, rlbl, rcol) in enumerate(zip(regimes, reg_short, reg_cols)):
        vals = [d_cnn["aug_ablation_64"][t][v][rk]["score"] for _, t, v in task_specs]
        ax.bar(xg + (ri - 1.5) * w, vals, width=w, color=rcol, edgecolor="black", linewidth=0.5, label=rlbl.replace("\n", " "))

    ax.set_xticks(xg)
    ax.set_xticklabels([s[0] for s in task_specs], fontsize=9.0)
    ax.set_ylim(0.55, 0.99)
    ax.set_ylabel("10-Fold CV Score (AUC or Macro-F1)")
    ax.set_title("(d) Physical Data Augmentation Regime Ablation (64×64)", fontweight="bold", color="black")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=8.6, frameon=True)

    out = FIG_DIR / "fig4_cnn_resolution_aug_ablation.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
