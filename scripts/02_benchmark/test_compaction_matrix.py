"""Quick comparative test & visualization of the Normalized Compaction / Folding Matrix F_ij vs. raw D_bar_ij.

Compares on ATLAS NR (N=1,068, 10-fold CV, 64x64 2D CNN on GPU):
  1. Raw Static D_bar (baseline)
  2. Linear Compaction F_ij(nu=1.0) = 1 - D_ij / (|j-i| * 3.8)
  3. Flory-scaled Compaction F_ij(nu=0.5) = clip(1 - D_ij / (|j-i|^0.5 * 3.8), 0, 1)
  4. Combined [D_bar, F_ij(nu=1.0), F_ij(nu=0.5)]

Also generates a high-resolution side-by-side figure for 2ygs_A (rigid) and 4fhr_B (2-domain hinge).
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
REPO_ROOT = STUDY_DIR.parents[1]
CACHE_DIR = REPO_ROOT / "caid_baseline" / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
UNIPROT_JSON = REPO_ROOT / "caid_baseline" / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"
OUT_FIG = STUDY_DIR / "figures" / "compaction_matrix_comparison.png"
OUT_JSON = STUDY_DIR / "results" / "compaction_matrix_quick_test.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D0 = 3.80


def compute_matrices(xyz: np.ndarray):
    """xyz: (T, L, 3) in Angstroms -> D_bar, F_lin (nu=1), F_flory (nu=0.5)."""
    # Subsample 25 frames for fast exact mean distance
    idx = np.linspace(0, xyz.shape[0] - 1, 25).astype(int)
    pts = xyz[idx]
    dists = np.linalg.norm(pts[:, :, None, :] - pts[:, None, :, :], axis=-1)
    d_bar = dists.mean(axis=0).astype(np.float32)  # (L, L)
    L = d_bar.shape[0]
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]).astype(np.float32)
    sep_safe = np.maximum(sep, 1.0)

    f_lin = np.clip(1.0 - d_bar / (sep_safe * D0), 0.0, 1.0)
    np.fill_diagonal(f_lin, 0.0)

    f_flory = np.clip(1.0 - d_bar / (np.sqrt(sep_safe) * D0), -0.5, 1.0)
    # Rescale [-0.5, 1.0] -> [0, 1] for visualization/CNN
    f_flory_01 = np.clip((f_flory + 0.5) / 1.5, 0.0, 1.0)
    np.fill_diagonal(f_flory_01, 0.0)
    return d_bar, f_lin, f_flory_01


def resize_mat(mat: np.ndarray, size: int = 64) -> np.ndarray:
    t = torch.from_numpy(mat)[None, None, :, :]
    out = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return out[0, 0].numpy().astype(np.float32)


def make_comparison_figure():
    targets = [
        ("2nuk_A", "2nuk_A (Rigid Single-Domain)"),
        ("4fhr_B", "4fhr_B (2-Domain Hinge, L = 216)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6), constrained_layout=True)
    col_titles = [
        r"Raw Mean Distance $\bar{D}_{ij}$ ($\mathrm{\AA}$)",
        r"Linear Compaction $F_{ij} = 1 - \bar{D}_{ij} / (|j-i|\cdot 3.8)$",
        r"Flory-Scaled $F_{ij}^{(\nu=0.5)} = 1 - \bar{D}_{ij} / (|j-i|^{0.5}\cdot 3.8)$",
    ]
    for r, (pid, rtitle) in enumerate(targets):
        blob = np.load(CACHE_DIR / f"{pid}.npz")
        d_bar, f_lin, f_flory = compute_matrices(blob["xyz_r1"])
        mats = [d_bar, f_lin, f_flory]
        cmaps = ["viridis", "magma", "magma"]
        vmins = [0.0, 0.0, 0.0]
        vmaxs = [float(np.percentile(d_bar, 99)), 1.0, 1.0]
        for c in range(3):
            ax = axes[r, c]
            im = ax.imshow(mats[c], cmap=cmaps[c], vmin=vmins[c], vmax=vmaxs[c], origin="upper")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(rtitle + "\nResidue i", fontsize=9.5, fontweight="bold")
            else:
                ax.set_ylabel("Residue i", fontsize=8.5)
            ax.set_xlabel("Residue j", fontsize=8.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220)
    plt.close(fig)
    print(f"Saved comparison figure -> {OUT_FIG}", flush=True)


class SmallCNN64(nn.Module):
    def __init__(self, in_ch: int, n_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 24, 3, padding=1), nn.BatchNorm2d(24), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(96, n_out)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


def eval_cnn_10fold(X: np.ndarray, y: np.ndarray, n_classes: int, metric: str) -> float:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof = np.zeros((len(y), n_classes), dtype=np.float32)
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).long().to(DEVICE)
    for f_i, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        torch.manual_seed(42 + f_i)
        mdl = SmallCNN64(X.shape[1], n_classes).to(DEVICE)
        cnt = np.bincount(y[tr], minlength=n_classes).astype(np.float32)
        w = torch.from_numpy(len(tr) / np.maximum(cnt * n_classes, 1.0)).to(DEVICE)
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-2)
        tr_i = torch.from_numpy(tr).long().to(DEVICE)
        va_i = torch.from_numpy(va).long().to(DEVICE)
        mdl.train()
        for _ in range(25):
            perm = tr_i[torch.randperm(len(tr_i), device=DEVICE)]
            for s in range(0, len(perm), 32):
                b = perm[s : s + 32]
                if len(b) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                loss = crit(mdl(X_t[b]), y_t[b])
                loss.backward()
                opt.step()
        mdl.eval()
        with torch.no_grad():
            oof[va] = torch.softmax(mdl(X_t[va_i]), dim=-1).cpu().numpy()
    if metric == "ROC-AUC":
        return float(roc_auc_score(y, oof[:, 1]))
    return float(f1_score(y, oof.argmax(axis=1), average="macro"))


def main():
    t0 = time.time()
    make_comparison_figure()

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    N = len(manifest)
    print(f"Computing 64x64 matrices for all {N} ATLAS proteins...", flush=True)
    X_all = np.zeros((N, 3, 64, 64), dtype=np.float32)
    for i, it in enumerate(manifest):
        blob = np.load(CACHE_DIR / f"{it['pid']}.npz")
        d_bar, f_lin, f_flory = compute_matrices(blob["xyz_r1"])
        X_all[i, 0] = resize_mat(d_bar / max(float(d_bar.max()), 1.0), 64)
        X_all[i, 1] = resize_mat(f_lin, 64)
        X_all[i, 2] = resize_mat(f_flory, 64)

    # Tasks
    y_sword = np.array([1 if it.get("sword_multi") else 0 for it in manifest])
    cath_map = {"Mainly Alpha": 0, "Mainly Beta": 1, "Alpha Beta": 2}
    idx_cath = np.array([i for i, it in enumerate(manifest) if str(it.get("cath", "")).strip() in cath_map])
    y_cath = np.array([cath_map[str(manifest[i]["cath"]).strip()] for i in idx_cath])
    uni = json.loads(UNIPROT_JSON.read_text(encoding="utf-8"))
    idx_enz = np.array([i for i, it in enumerate(manifest) if (uni.get(it.get("uniprot", "")) or uni.get(it["pid"])) is not None])
    y_enz = np.array([1 if len((uni.get(manifest[i].get("uniprot", "")) or uni.get(manifest[i]["pid"])).get("ec", [])) > 0 else 0 for i in idx_enz])

    tasks = [
        ("SWORD_binary", np.arange(N), y_sword, 2, "ROC-AUC"),
        ("CATH_3class", idx_cath, y_cath, 3, "Macro-F1"),
        ("Enzyme_binary", idx_enz, y_enz, 2, "ROC-AUC"),
    ]
    configs = [
        ("Raw D_bar", [0]),
        ("Linear F_ij (nu=1.0)", [1]),
        ("Flory F_ij (nu=0.5)", [2]),
        ("Combined [D_bar + F_lin + F_flory]", [0, 1, 2]),
    ]

    res = {}
    for tname, idx, y, nc, met in tasks:
        res[tname] = {}
        print(f"\n=== {tname} ({met}) ===", flush=True)
        for cname, chs in configs:
            sc = eval_cnn_10fold(X_all[idx][:, chs], y, nc, met)
            res[tname][cname] = round(sc, 4)
            print(f"  {cname:36s}: {sc:.4f}", flush=True)

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
