"""Study 1 — 2D Pixel-Matrix CNN + Physical Data Augmentation + Resolution Ablation (256, 128, 64, 32)
on all 1,068 NR ATLAS proteins (10-fold Stratified CV, zero leakage, FP16 AMP on GPU).

Phase 1: Precompute 256x256 float16 4-channel pixel tensors [D_bar_norm, sigma_norm, sigma_abs, DCCM] for R1/R2/R3.
Phase 2: Resolution ablation (256 -> 128 -> 64 -> 32) on SWORD_binary, CATH_3class, Enzyme_binary, GO_ATP, GO_DNA
         comparing NoAug (1x) vs +All_Aug +TTA (8x: R1+R2+R3 + NC_Flip + SeqWarp + TermCrop + noise).
Phase 3: Full 4-regime augmentation ablation (NoAug, +RealReplicas, +GeoAug+TTA, +All_Aug+TTA) at best resolution.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

STUDY_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
GO_EC_JSON = ROOT / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"
PIXEL_CACHE = CACHE_DIR / "pixel256_r123_nr1068.f16.npy"
COMPACT_CACHE = CACHE_DIR / "compaction256_r123_nr1068.f16.npy"
D0_CA = 3.80


def extract_compaction_res(xyz: np.ndarray, grid: int = 256) -> np.ndarray:
    """Build 2-channel (2, grid, grid) float16 compaction tensor:
      - ch0: Linear Compaction F_ij(nu=1.0) = clip(1 - D_bar / (|j-i| * 3.80), 0, 1)
      - ch1: Flory-Scaled Compaction F_ij(nu=0.5) = clip((1 - D_bar / (|j-i|^0.5 * 3.80) + 0.5) / 1.5, 0, 1)
    """
    xyz_v = xyz[::4].astype(np.float32)  # 26 frames (4 ns stride)
    D = np.linalg.norm(xyz_v[:, :, None, :] - xyz_v[:, None, :, :], axis=-1)
    D_mean = D.mean(axis=0)
    L = D_mean.shape[0]
    sep = np.maximum(np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]).astype(np.float32), 1.0)

    f_lin = np.clip(1.0 - D_mean / (sep * D0_CA), 0.0, 1.0)
    np.fill_diagonal(f_lin, 0.0)

    f_flory = np.clip((1.0 - D_mean / (np.sqrt(sep) * D0_CA) + 0.5) / 1.5, 0.0, 1.0)
    np.fill_diagonal(f_flory, 0.0)

    t = torch.from_numpy(np.stack([f_lin, f_flory], axis=0)).unsqueeze(0)
    return F.interpolate(t, size=(grid, grid), mode="bilinear", align_corners=False)[0].numpy().astype(np.float16)


def precompute_compaction_256(manifest: list[dict]) -> np.ndarray:
    if COMPACT_CACHE.exists():
        arr = np.load(COMPACT_CACHE, mmap_mode="r")
        if arr.shape[0] == len(manifest):
            print(f"Loaded mmap 256x256 compaction cache {arr.shape} from {COMPACT_CACHE}", flush=True)
            return arr
    N = len(manifest)
    out = np.zeros((N, 3, 2, 256, 256), dtype=np.float16)
    print(f"Precomputing 256x256 float16 2-channel compaction tensors [F_lin, F_flory] (R1/R2/R3) for {N} proteins...", flush=True)
    for i, it in enumerate(manifest):
        blob = np.load(CACHE_DIR / f"{it['pid']}.npz")
        out[i, 0] = extract_compaction_res(blob["xyz_r1"], 256)
        out[i, 1] = extract_compaction_res(blob["xyz_r2"], 256)
        out[i, 2] = extract_compaction_res(blob["xyz_r3"], 256)
        if (i + 1) % 200 == 0 or i + 1 == N:
            print(f"  Compaction 256x256 [{i + 1}/{N}]", flush=True)
    np.save(COMPACT_CACHE, out)
    return np.load(COMPACT_CACHE, mmap_mode="r")

OUT_JSON = STUDY_DIR / "results" / "study1_cnn_res_aug_1068_results.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_CNN_RES_AUG_1068_REPORT.md"


def extract_pixel_res(xyz: np.ndarray, grid: int = 256) -> np.ndarray:
    """Build 4-channel (4, grid, grid) float16 tensor: [D_bar_norm, sigma_norm, sigma_abs, DCCM]."""
    xyz_v = xyz[::2].astype(np.float32)  # 51 frames (2 ns stride)
    D = np.linalg.norm(xyz_v[:, :, None, :] - xyz_v[:, None, :, :], axis=-1)
    D_mean = D.mean(axis=0)
    D_std = D.std(axis=0)
    np.fill_diagonal(D_mean, 0.0)
    np.fill_diagonal(D_std, 0.0)

    diff = xyz_v - xyz_v.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=0)) + 1e-12
    dccm = np.clip((np.einsum("tik,tjk->ij", diff, diff) / xyz_v.shape[0]) / np.outer(norms, norms), -1.0, 1.0)

    c0 = D_mean / (D_mean.max() + 1e-6)
    c1 = D_std / (D_std.max() + 1e-6)
    c2 = np.clip(D_std / 10.0, 0.0, 2.0)
    c3 = dccm

    t = torch.from_numpy(np.stack([c0, c1, c2, c3], axis=0)).unsqueeze(0)
    return F.interpolate(t, size=(grid, grid), mode="bilinear", align_corners=False)[0].numpy().astype(np.float16)


def precompute_pixels_256(manifest: list[dict]) -> np.ndarray:
    if PIXEL_CACHE.exists():
        arr = np.load(PIXEL_CACHE, mmap_mode="r")
        if arr.shape[0] == len(manifest):
            print(f"Loaded mmap 256x256 pixel cache {arr.shape} from {PIXEL_CACHE}", flush=True)
            return arr
    N = len(manifest)
    out = np.zeros((N, 3, 4, 256, 256), dtype=np.float16)
    print(f"Precomputing 256x256 float16 4-channel pixel tensors (R1/R2/R3) for {N} proteins...", flush=True)
    for i, it in enumerate(manifest):
        blob = np.load(CACHE_DIR / f"{it['pid']}.npz")
        out[i, 0] = extract_pixel_res(blob["xyz_r1"], 256)
        out[i, 1] = extract_pixel_res(blob["xyz_r2"], 256)
        out[i, 2] = extract_pixel_res(blob["xyz_r3"], 256)
        if (i + 1) % 150 == 0 or i + 1 == N:
            print(f"  Pixels 256x256 [{i + 1}/{N}]", flush=True)
    np.save(PIXEL_CACHE, out)
    return np.load(PIXEL_CACHE, mmap_mode="r")


def resize_batch_from_256(
    pix256: np.ndarray,
    idxs: list[int],
    channels: list[int],
    res: int,
    comp256: np.ndarray = None,
) -> np.ndarray:
    """Load subset (M, 3, C, res, res) float16 by downsampling from 256x256 cache (+ optional compaction channels)."""
    M = len(idxs)
    extra_c = 2 if comp256 is not None else 0
    C = len(channels) + extra_c
    out = np.zeros((M, 3, C, res, res), dtype=np.float16)
    for ii, orig_i in enumerate(idxs):
        arr = np.asarray(pix256[orig_i], dtype=np.float32)[:, channels, :, :]
        if comp256 is not None:
            carr = np.asarray(comp256[orig_i], dtype=np.float32)  # (3, 2, 256, 256)
            arr = np.concatenate([arr, carr], axis=1)
        assert arr.shape == (3, C, 256, 256), f"Unexpected shape {arr.shape}"
        if res == 256:
            out[ii] = arr.astype(np.float16)
        else:
            t = torch.from_numpy(arr)
            out[ii] = F.interpolate(t, size=(res, res), mode="bilinear", align_corners=False).numpy().astype(np.float16)
    return out


# ---------- Fast Exact 2D Symmetric Matrix Augmentations (on GPU) ----------
def aug_nc_flip(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=[-2, -1])


def aug_seq_warp(x: torch.Tensor, gamma: float) -> torch.Tensor:
    B, _, H, _ = x.shape
    u = torch.linspace(0.0, 1.0, H, device=x.device, dtype=x.dtype)
    g = (u ** gamma) * 2.0 - 1.0
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def aug_term_crop(x: torch.Tensor, side: str = "N", frac: float = 0.08) -> torch.Tensor:
    H = x.shape[-1]
    px = max(2, int(round(H * frac)))
    sub = x[:, :, px:, px:] if side == "N" else x[:, :, :-px, :-px]
    return F.interpolate(sub, size=(H, H), mode="bilinear", align_corners=False)


class MultiResMatrixCNN(nn.Module):
    """Resolution-adaptive ResCNN (handles 32, 64, 128, 256 cleanly with comparable receptive field)."""
    def __init__(self, in_ch: int, n_classes: int, res: int):
        super().__init__()
        stride0 = 2 if res >= 128 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=5 if res >= 128 else 3, stride=stride0, padding=2 if res >= 128 else 1),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24),
        )
        layers = [
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 80, 3, padding=1), nn.BatchNorm2d(80), nn.GELU(),
        ]
        if res >= 256:
            layers.extend([
                nn.MaxPool2d(2),
                nn.Conv2d(80, 96, 3, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            ])
            feat_c = 96
        else:
            feat_c = 80
        layers.append(nn.AdaptiveAvgPool2d((2, 2)))
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(feat_c * 4, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        h = self.stem(x)
        h = F.gelu(h + self.b1(h))
        h = self.encoder(h)
        return self.head(h)


def eval_cnn_10fold(
    sub_pix: np.ndarray,
    y: np.ndarray,
    res: int,
    regime: str,
    is_binary: bool,
) -> dict:
    """sub_pix: (M, 3, C, res, res) float32 on CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    M, _, C, _, _ = sub_pix.shape
    n_cls = len(np.unique(y))
    probs_all = np.zeros((M, n_cls), dtype=np.float64)

    counts = np.bincount(y, minlength=n_cls).astype(np.float32)
    cls_w = torch.tensor(counts.sum() / (n_cls * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)

    use_reps = regime in ("+RealReplicas (3x)", "+All_Aug +TTA (8x)")
    use_geo = regime in ("+GeoAug +TTA (6x)", "+All_Aug +TTA (8x)")
    use_tta = use_geo
    epochs = 26 if use_geo else 34
    bs = 32 if res >= 256 else 64

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    for fold, (tr, te) in enumerate(skf.split(np.zeros(M), y)):
        torch.manual_seed(42 + fold)
        tr_r1 = sub_pix[tr, 0].astype(np.float32)
        mu = tr_r1.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        sd = (tr_r1.std(axis=(0, 2, 3), keepdims=True) + 1e-6).astype(np.float32)

        # Keep full fold training pool directly in RTX 3060 VRAM as float16 (~1.5 GB max at 256x256!)
        r_indices = [0, 1, 2] if use_reps else [0]
        x_pool_np = np.concatenate([((sub_pix[tr, r_i].astype(np.float32) - mu) / sd).astype(np.float16) for r_i in r_indices], axis=0)
        y_pool_np = np.concatenate([y[tr] for _ in r_indices], axis=0).astype(np.int64)
        x_pool = torch.from_numpy(x_pool_np).to(device)
        y_pool = torch.from_numpy(y_pool_np).to(device)
        n_pool = x_pool.shape[0]

        model = MultiResMatrixCNN(C, n_cls, res).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        rng = np.random.default_rng(100 + fold)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_pool, device=device)
            for b0 in range(0, n_pool, bs):
                bi = perm[b0:b0 + bs]
                xb = x_pool[bi].float()
                yb = y_pool[bi]

                # Online physical geometric augmentation (zero PCIe overhead!)
                if use_geo:
                    if rng.random() < 0.5:
                        xb = aug_nc_flip(xb)
                    u_r = rng.random()
                    if u_r < 0.35:
                        xb = aug_seq_warp(xb, float(rng.choice([0.78, 1.28])))
                    elif u_r < 0.60:
                        xb = aug_term_crop(xb, "N" if rng.random() < 0.5 else "C", 0.08)
                    if regime == "+All_Aug +TTA (8x)":
                        xb = xb + 0.03 * torch.randn_like(xb)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    loss = F.cross_entropy(model(xb), yb, weight=cls_w)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        model.eval()
        with torch.no_grad():
            x_te_np = ((sub_pix[te, 0].astype(np.float32) - mu) / sd).astype(np.float32)
            p_list = []
            for b0 in range(0, len(te), bs):
                xb = torch.from_numpy(x_te_np[b0:b0 + bs]).to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    p = F.softmax(model(xb), dim=-1)
                    if use_tta:
                        pf = F.softmax(model(aug_nc_flip(xb)), dim=-1)
                        p = 0.5 * (p + pf)
                p_list.append(p.float().cpu().numpy())
            probs_all[te] = np.concatenate(p_list, axis=0)
        del x_pool, y_pool, model, opt, sched
        if device == "cuda":
            torch.cuda.empty_cache()

    preds = np.argmax(probs_all, axis=1)
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(400):
        bi = rng.integers(0, M, size=M)
        if len(np.unique(y[bi])) < n_cls:
            continue
        boot.append(float(roc_auc_score(y[bi], probs_all[bi, 1])) if is_binary else float(f1_score(y[bi], preds[bi], average="macro")))
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
    return {
        "metric": "ROC-AUC" if is_binary else "Macro-F1",
        "score": round(float(roc_auc_score(y, probs_all[:, 1])) if is_binary else float(f1_score(y, preds, average="macro")), 4),
        "ci95": ci,
        "bal_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "acc": round(float(accuracy_score(y, preds)), 4),
    }


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    go_ec_map = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))
    items = [{**it, **go_ec_map.get(it["pid"], {})} for it in manifest]
    pix256 = precompute_pixels_256(manifest)
    comp256 = precompute_compaction_256(manifest)
    only_full = ("--only-full-video" in sys.argv)
    N = len(items)

    cath_main = ["Alpha Beta", "Mainly Alpha", "Mainly Beta"]
    idx_cath = [i for i, it in enumerate(items) if it["cath"] in cath_main]
    idx_enz = [i for i, it in enumerate(items) if it.get("ec_top") not in (None, "Unknown")]

    tasks = [
        ("SWORD_binary", list(range(N)), np.array([it["sword_multi"] for it in items]), True),
        ("CATH_3class", idx_cath, np.array([cath_main.index(items[i]["cath"]) for i in idx_cath]), False),
        ("Enzyme_binary", idx_enz, np.array([1 if items[i]["is_enzyme"] else 0 for i in idx_enz]), True),
        ("GO_ATP_binding", list(range(N)), np.array([1 if any(g["term"] == "ATP binding" for g in it.get("go_f", [])) else 0 for it in items]), True),
        ("GO_DNA_binding", list(range(N)), np.array([1 if any(g["term"] == "DNA binding" for g in it.get("go_f", [])) else 0 for it in items]), True),
    ]

    resolutions = [256, 128, 64, 32]
    views = [("CNN_Pure_Dynamics", [1, 2, 3], False), ("CNN_Full_Video", [0, 1, 2, 3], True)]

    if only_full and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print("Loaded existing JSON to preserve CNN_Pure_Dynamics and refresh CNN_Full_Video (+Compaction).", flush=True)
    else:
        results = {"n_proteins": N, "resolutions": resolutions, "resolution_ablation": {}, "aug_ablation_64": {}}
    results["full_video_channels"] = ["D_bar_norm", "sigma_norm", "sigma_abs", "DCCM", "F_lin(nu=1.0)", "F_flory(nu=0.5)"]

    skip_tasks = set()
    for arg in sys.argv[1:]:
        if arg.startswith("--skip-tasks="):
            skip_tasks = set(arg.split("=", 1)[1].split(","))

    # Phase 2: Resolution ablation (256 -> 128 -> 64 -> 32) comparing NoAug vs +All_Aug +TTA
    for tname, idxs, y, is_bin in tasks:
        if tname in skip_tasks:
            print(f"\n[SKIP-TASK] {tname} preserved from cache.", flush=True)
            continue
        print(f"\n================ Resolution Ablation: {tname} (N={len(idxs)}) ================", flush=True)
        results["resolution_ablation"].setdefault(tname, {})
        for vname, chs, use_comp in views:
            if only_full and vname == "CNN_Pure_Dynamics" and vname in results["resolution_ablation"][tname]:
                print(f"  [KEEP] {vname} preserved from cache.", flush=True)
                continue
            results["resolution_ablation"][tname][vname] = {}
            for res in resolutions:
                sub_pix = resize_batch_from_256(pix256, idxs, chs, res, comp256 if use_comp else None)
                m_no = eval_cnn_10fold(sub_pix, y, res, "NoAug (1x)", is_bin)
                m_au = eval_cnn_10fold(sub_pix, y, res, "+All_Aug +TTA (8x)", is_bin)
                results["resolution_ablation"][tname][vname][str(res)] = {"NoAug": m_no, "AllAug_TTA": m_au}
                print(
                    f"  {vname:18s} | {res:3d}x{res:<3d} | NoAug={m_no['score']:.4f} -> AllAug={m_au['score']:.4f} "
                    f"(delta={m_au['score'] - m_no['score']:+.4f})",
                    flush=True,
                )
                OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Phase 3: Full 4-regime augmentation ablation at 64x64 on SWORD, CATH, Enzyme
    print("\n================ 4-Regime Augmentation Ablation @ 64x64 ================", flush=True)
    for tname, idxs, y, is_bin in tasks[:3]:
        results["aug_ablation_64"].setdefault(tname, {})
        for vname, chs, use_comp in views:
            if only_full and vname == "CNN_Pure_Dynamics" and vname in results["aug_ablation_64"][tname]:
                print(f"  [KEEP 64x64] {tname} | {vname} preserved from cache.", flush=True)
                continue
            sub_pix = resize_batch_from_256(pix256, idxs, chs, 64, comp256 if use_comp else None)
            results["aug_ablation_64"][tname][vname] = {}
            for reg in ["NoAug (1x)", "+RealReplicas (3x)", "+GeoAug +TTA (6x)", "+All_Aug +TTA (8x)"]:
                m = eval_cnn_10fold(sub_pix, y, 64, reg, is_bin)
                results["aug_ablation_64"][tname][vname][reg] = m
                print(f"  {tname:14s} | {vname:18s} | {reg:20s} -> {m['score']:.4f} {m['ci95']}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build clean Markdown report
    ref_json = STUDY_DIR / "results" / "study1_atlas1068_results.json"
    ref_data = json.loads(ref_json.read_text(encoding="utf-8"))["tasks_10fold_5seeds"] if ref_json.exists() else {}

    lines = [
        f"# Study 1 — 2D Pixel-Matrix CNN: Resolution Ablation (256→128→64→32) & Physical Data Augmentation (N = {N}, 10-Fold CV)",
        "",
        "## 1. Resolution Ablation (256, 128, 64, 32) — NoAug vs. +All_Aug +TTA",
        "",
    ]
    for tname, td in results["resolution_ablation"].items():
        lines.append(f"### {tname}")
        if tname in ref_data:
            lr_d = ref_data[tname]["views"]["Pure Dynamics (R1)"]["mean"]
            lr_f = ref_data[tname]["views"]["Full Video (Stat+Dyn)"]["mean"]
            lr_e = ref_data[tname]["views"]["Sequence (ESM-2)"]["mean"]
            lines.append(f"- *LogReg 10-fold baselines:* `Pure Dynamics` = **{lr_d:.4f}**, `Full Video` = **{lr_f:.4f}**, `ESM-2` = **{lr_e:.4f}**")
        lines.append("")
        lines.append("| CNN View | Res | NoAug (1x) | +All_Aug +TTA | Δ Aug | 95% CI (AllAug) |")
        lines.append("|---|---|---:|---:|---:|---|")
        for vname in ["CNN_Pure_Dynamics", "CNN_Full_Video"]:
            for res in resolutions:
                pair = td[vname][str(res)]
                s0, s1 = pair["NoAug"]["score"], pair["AllAug_TTA"]["score"]
                ci = pair["AllAug_TTA"]["ci95"]
                lines.append(f"| `{vname}` | `{res}×{res}` | {s0:.4f} | **{s1:.4f}** | {s1 - s0:+.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
        lines.append("")

    lines.append("## 2. 4-Regime Data Augmentation Ablation at 64×64")
    for tname, td in results["aug_ablation_64"].items():
        lines.append(f"\n### {tname} (64×64)")
        lines.append("| CNN View | Regime | Score | Δ vs NoAug | 95% CI | Bal-Acc |")
        lines.append("|---|---|---:|---:|---|---:|")
        for vname in ["CNN_Pure_Dynamics", "CNN_Full_Video"]:
            b0 = td[vname]["NoAug (1x)"]["score"]
            for reg, m in td[vname].items():
                ds = "—" if reg == "NoAug (1x)" else f"{m['score'] - b0:+.4f}"
                lines.append(f"| `{vname}` | {reg} | **{m['score']:.4f}** | {ds} | [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] | {m['bal_acc']:.4f} |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full Resolution + Augmentation CNN report -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
