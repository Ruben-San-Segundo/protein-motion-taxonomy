"""Study 1 Master Experiment — Full Non-Redundant ATLAS (N=1,068 x R1/R2/R3) + UniProt GO/EC.

Computes:
  1. Direct cross-modal space alignment (Linear CKA): Sequence (ESM-2) vs Static (D_bar) vs Dynamics (R1/R2/R3) vs Function (GO-MF).
  2. 10-fold Stratified CV (5 seeds, mean +/- SD, 95% bootstrap CI, Random-Label Chance control) across:
     - Structure: CATH_3class, ECOD_top8, SWORD_binary
     - Function : Enzyme_binary, EC_6class, Top-5 GO-MF binary tasks
     - Motion   : Unsupervised Motion Cluster predicted from Sequence / Static Structure
  3. Unsupervised Protein Motion Taxonomy (K=2..8 selection, K=4 physical regimes) +
     Cross-Replicate Reproducibility (R1 vs R2 vs R3 agreement, ARI, NMI) +
     Orthogonality vs CATH/ECOD/SWORD +
     FDR-corrected Fisher Exact Functional Enrichment (GO-MF & EC).
"""
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore")

STUDY_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
GO_EC_JSON = ROOT / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"
ESM2_DIR = ROOT / "models" / "esm2_t30_150M_UR50D"

OUT_JSON = STUDY_DIR / "results" / "study1_atlas1068_results.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_ATLAS1068_REPORT.md"

SEEDS = [42, 43, 44, 45, 46]


def block_pool_upper_tri(mat: np.ndarray, grid: int = 10) -> np.ndarray:
    L = mat.shape[0]
    edges = np.linspace(0, L, grid + 1, dtype=int)
    out = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        a0, a1 = edges[i], max(edges[i] + 1, edges[i + 1])
        for j in range(i, grid):
            b0, b1 = edges[j], max(edges[j] + 1, edges[j + 1])
            out[i, j] = float(mat[a0:a1, b0:b1].mean())
    return out[np.triu_indices(grid, k=0)]


def extract_rep_features(xyz: np.ndarray, rmsf: np.ndarray, need_static: bool = True):
    """Extract (dyn_full_vec, static_vec, dyn_sig16, raw_stats) from a single replicate (101, L, 3)."""
    xyz = xyz.astype(np.float32)
    T, L, _ = xyz.shape
    mean_xyz = xyz.mean(axis=0, keepdims=True)
    diff = xyz - mean_xyz

    # Subsample 51 frames (2 ns step) for LxL distance video on large L to keep fast & exact
    xyz_v = xyz[::2]  # 51 frames
    D = np.linalg.norm(xyz_v[:, :, None, :] - xyz_v[:, None, :, :], axis=-1)
    D_mean = D.mean(axis=0)
    D_std = D.std(axis=0)
    np.fill_diagonal(D_mean, 0.0)
    np.fill_diagonal(D_std, 0.0)

    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :])
    m_local = (sep >= 2) & (sep <= 6)
    m_med = (sep >= 7) & (sep <= 25)
    m_long = sep > 25
    m_all = sep >= 2

    # --- Static features ---
    static_vec = None
    if need_static:
        sf = []
        for k in [2, 3, 4, 5, 6, 8, 12, 20]:
            if k < L:
                dk = np.diagonal(D_mean, offset=k)
                sf.extend([float(dk.mean()), float(dk.std()), float(np.percentile(dk, 25)), float(np.percentile(dk, 75))])
            else:
                sf.extend([0.0, 0.0, 0.0, 0.0])
        for mask in [m_local, m_med, m_long, m_all]:
            v = D_mean[mask]
            if len(v) > 0:
                sf.extend([float(v.mean()), float(v.std()), float((v < 8.0).mean()), float((v < 12.0).mean()), float(np.percentile(v, 10)), float(np.percentile(v, 50))])
            else:
                sf.extend([0.0] * 6)
        rg_mean = float(np.sqrt(np.mean(np.sum((mean_xyz[0] - mean_xyz[0].mean(axis=0)) ** 2, axis=-1))))
        sf.extend([float(L), rg_mean, rg_mean / (L ** (1.0 / 3.0) + 1e-6)])
        sf.extend(block_pool_upper_tri(D_mean / (D_mean.max() + 1e-6), grid=10).tolist())
        static_vec = np.nan_to_num(np.array(sf, dtype=np.float32))

    # --- Pure dynamic features ---
    df = []
    for mask in [m_local, m_med, m_long, m_all]:
        v = D_std[mask]
        if len(v) > 0:
            df.extend([float(v.mean()), float(v.std()), float(np.percentile(v, 50)), float(np.percentile(v, 90)), float(np.percentile(v, 99))])
        else:
            df.extend([0.0] * 5)

    half = L // 2
    q11 = float(D_std[:half, :half].mean())
    q22 = float(D_std[half:, half:].mean())
    q12 = float(D_std[:half, half:].mean())
    hinge_ratio = float(np.clip(q12 / (0.5 * (q11 + q22) + 1e-6), 0.0, 5.0))
    df.extend([q11, q22, q12, hinge_ratio])
    df.extend(block_pool_upper_tri(D_std / (D_std.max() + 1e-6), grid=10).tolist())
    df.extend(block_pool_upper_tri(D_std, grid=6).tolist())

    # Temporal LPF on live dD(t) (dt = 2 ns)
    dD = D - D_mean[None, :, :]
    raw_e = float(np.mean(dD ** 2)) + 1e-12
    lpf2 = float(np.mean(gaussian_filter1d(dD, sigma=1.0, axis=0, mode="reflect") ** 2) / raw_e)
    lpf6 = float(np.mean(gaussian_filter1d(dD, sigma=3.0, axis=0, mode="reflect") ** 2) / raw_e)
    df.extend([lpf2, lpf6, float(1.0 - lpf2)])

    # Rg(t) + FFT
    rg_t = np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=1, keepdims=True)) ** 2, axis=-1), axis=1))
    rg_cv = float(rg_t.std() / (rg_t.mean() + 1e-6))
    fft_p = np.abs(np.fft.rfft(rg_t - rg_t.mean())) ** 2
    fft_p = fft_p / (fft_p.sum() + 1e-12)
    nb = len(fft_p)
    df.extend([float(rg_t.std()), rg_cv, float(fft_p[1:max(2, nb // 8)].sum()), float(fft_p[max(2, nb // 8):max(3, nb // 3)].sum()), float(fft_p[max(3, nb // 3):].sum())])

    # PCA collectivity spectrum
    X = diff.reshape(T, -1)
    gram = (X @ X.T) / max(1, T - 1)
    evals = np.maximum(np.sort(np.linalg.eigvalsh(gram))[::-1], 0.0)
    vr = evals / (evals.sum() + 1e-12)
    eff_dim = float((evals.sum() ** 2) / (np.sum(evals ** 2) + 1e-12))
    spec_ent = float(-np.sum(vr[vr > 1e-9] * np.log(vr[vr > 1e-9])))
    df.extend([float(vr[0]), float(vr[1]), float(vr[2]), float(vr[:3].sum()), float(vr[:5].sum()), float(vr[:10].sum()), eff_dim, spec_ent])

    # RMSF spatial profile
    mean_r = float(rmsf.mean())
    med_r = float(np.median(rmsf))
    max_r = float(rmsf.max())
    cv_r = float(rmsf.std() / (mean_r + 1e-6))
    n15 = max(4, int(0.15 * L))
    term_max = float(max(rmsf[:n15].max(), rmsf[-n15:].max()))
    mid_max = float(rmsf[n15:-n15].max()) if L > 2 * n15 else max_r
    mid_term = float(np.clip(mid_max / (term_max + 1e-6), 0.0, 4.0))
    term_share = float((rmsf[:n15].sum() + rmsf[-n15:].sum()) / (rmsf.sum() + 1e-6))
    deciles = [float(rmsf[int(i * L / 10):max(int(i * L / 10) + 1, int((i + 1) * L / 10))].mean()) for i in range(10)]
    dec_norm = [v / (mean_r + 1e-6) for v in deciles]
    df.extend([mean_r, med_r, float(rmsf.std()), max_r, float(np.percentile(rmsf, 90)), term_max, mid_max, mid_term] + dec_norm)

    # DCCM summary
    norms = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=0)) + 1e-12
    dccm = np.clip((np.einsum("tik,tjk->ij", diff, diff) / T) / np.outer(norms, norms), -1.0, 1.0)
    dv = dccm[m_long] if m_long.any() else dccm[m_all]
    dccm_p5 = float(np.percentile(dv, 5))
    dccm_neg = float((dv < -0.4).mean())
    df.extend([float(dv.mean()), float(dv.std()), dccm_p5, float(np.percentile(dv, 10)), float(np.percentile(dv, 90)), dccm_neg, float((dv > 0.5).mean())])

    # Compact 16-dim signature for unsupervised Motion Taxonomy
    sig16 = np.array([
        np.log1p(mean_r), np.log1p(med_r), np.log1p(max_r), cv_r,
        mid_term, term_share, hinge_ratio, np.log1p(float(np.percentile(D_std, 90))),
        lpf2, lpf6, rg_cv, float(vr[0]), float(vr[:3].sum()), np.log1p(eff_dim), dccm_p5, dccm_neg,
    ], dtype=np.float32)

    raw_stats = {
        "mean_rmsf": round(mean_r, 2),
        "pc13_pct": round(100 * float(vr[:3].sum()), 1),
        "lpf2_pct": round(100 * lpf2, 1),
        "hinge_ratio": round(hinge_ratio, 2),
        "mid_term": round(mid_term, 2),
        "dccm_p5": round(dccm_p5, 2),
    }
    return np.nan_to_num(np.array(df, dtype=np.float32)), static_vec, np.nan_to_num(sig16), raw_stats


def extract_esm2_all(items: list[dict]) -> np.ndarray:
    cache_npy = CACHE_DIR / "esm2_150m_nr1068.npy"
    if cache_npy.exists():
        arr = np.load(cache_npy)
        if arr.shape[0] == len(items):
            return arr
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting ESM-2 150M embeddings on {device} for {len(items)} proteins...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ESM2_DIR))
    model = AutoModel.from_pretrained(str(ESM2_DIR)).to(device).eval()
    feats = []
    with torch.no_grad():
        for idx, it in enumerate(items):
            seq = it["sequence"][:1022]
            enc = tok(seq, return_tensors="pt", add_special_tokens=True).to(device)
            out = model(**enc).last_hidden_state[0, 1:-1].float().cpu().numpy()
            feats.append(np.concatenate([out.mean(axis=0), out.std(axis=0)], axis=0))
            if (idx + 1) % 200 == 0 or idx + 1 == len(items):
                print(f"  ESM-2 [{idx + 1}/{len(items)}]", flush=True)
    arr = np.stack(feats, axis=0).astype(np.float32)
    np.save(cache_npy, arr)
    return arr


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Kernel Alignment between two representation matrices (N, D1) and (N, D2)."""
    Xc = StandardScaler().fit_transform(X)
    Yc = StandardScaler().fit_transform(Y)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2)
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2)
    return float(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12))


def eval_10fold_multiseed(X: np.ndarray, y: np.ndarray, is_binary: bool = False) -> dict:
    """10-fold Stratified CV across 5 seeds + 95% bootstrap CI + Random-Label Chance control."""
    seed_scores = []
    seed_accs = []
    oof_probs_0 = None
    oof_preds_0 = None

    for si, seed in enumerate(SEEDS):
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        n_cls = len(np.unique(y))
        probs = np.zeros((len(y), n_cls), dtype=np.float64)
        for tr, te in skf.split(X, y):
            clf = Pipeline([
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, C=0.25, class_weight="balanced")),
            ])
            clf.fit(X[tr], y[tr])
            probs[te] = clf.predict_proba(X[te])
        preds = np.argmax(probs, axis=1)
        score = float(roc_auc_score(y, probs[:, 1])) if is_binary else float(f1_score(y, preds, average="macro"))
        seed_scores.append(score)
        seed_accs.append(float(balanced_accuracy_score(y, preds)))
        if si == 0:
            oof_probs_0 = probs
            oof_preds_0 = preds

    # 95% bootstrap CI on seed 0 OOF predictions
    rng = np.random.default_rng(42)
    boot = []
    N = len(y)
    for _ in range(500):
        bi = rng.integers(0, N, size=N)
        if len(np.unique(y[bi])) < len(np.unique(y)):
            continue
        if is_binary:
            boot.append(float(roc_auc_score(y[bi], oof_probs_0[bi, 1])))
        else:
            boot.append(float(f1_score(y[bi], oof_preds_0[bi], average="macro")))
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    # Random-Label Chance control (10-fold on shuffled labels)
    y_shuf = rng.permutation(y)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=99)
    probs_c = np.zeros((len(y), len(np.unique(y))), dtype=np.float64)
    for tr, te in skf.split(X, y_shuf):
        clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=800, C=0.25, class_weight="balanced"))])
        clf.fit(X[tr], y_shuf[tr])
        probs_c[te] = clf.predict_proba(X[te])
    chance = float(roc_auc_score(y_shuf, probs_c[:, 1])) if is_binary else float(f1_score(y_shuf, np.argmax(probs_c, axis=1), average="macro"))

    return {
        "metric": "ROC-AUC" if is_binary else "Macro-F1",
        "mean": round(float(np.mean(seed_scores)), 4),
        "sd": round(float(np.std(seed_scores)), 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "bal_acc": round(float(np.mean(seed_accs)), 4),
        "chance": round(chance, 4),
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * m / (rank + 1))
        q[idx] = val
        prev = val
    return q.tolist()


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    go_ec_map = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))

    items = []
    dyn_r1_list, stat_list = [], []
    sig_r1_list, sig_r2_list, sig_r3_list = [], [], []
    stats_r1_list = []

    print(f"Loading cached R1/R2/R3 MD videos from {CACHE_DIR}...", flush=True)
    for idx, it in enumerate(manifest):
        npz = CACHE_DIR / f"{it['pid']}.npz"
        if not npz.exists():
            continue
        blob = np.load(npz)
        d1, s1, sig1, st1 = extract_rep_features(blob["xyz_r1"], blob["rmsf_r1"], need_static=True)
        _, _, sig2, _ = extract_rep_features(blob["xyz_r2"], blob["rmsf_r2"], need_static=False)
        _, _, sig3, _ = extract_rep_features(blob["xyz_r3"], blob["rmsf_r3"], need_static=False)
        items.append({**it, **go_ec_map.get(it["pid"], {})})
        dyn_r1_list.append(d1)
        stat_list.append(s1)
        sig_r1_list.append(sig1)
        sig_r2_list.append(sig2)
        sig_r3_list.append(sig3)
        stats_r1_list.append(st1)
        if (len(items)) % 150 == 0:
            print(f"  Processed {len(items)} proteins...", flush=True)

    N = len(items)
    print(f"Loaded N={N} complete R1/R2/R3 ATLAS NR proteins!", flush=True)

    X_dyn = np.stack(dyn_r1_list, axis=0)
    X_stat = np.stack(stat_list, axis=0)
    X_vid = np.concatenate([X_dyn, X_stat], axis=1)
    X_esm = extract_esm2_all(items)
    X_all = np.concatenate([X_vid, X_esm], axis=1)

    S1 = np.stack(sig_r1_list, axis=0)
    S2 = np.stack(sig_r2_list, axis=0)
    S3 = np.stack(sig_r3_list, axis=0)

    # --- 1. Unsupervised Motion Taxonomy (fitted on R1, validated on R2 & R3) ---
    scaler = StandardScaler().fit(S1)
    S1s = scaler.transform(S1)
    S2s = scaler.transform(S2)
    S3s = scaler.transform(S3)

    k_sel = []
    for k in range(2, 8):
        lbl = KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(S1s)
        k_sel.append({"k": k, "sil": round(float(silhouette_score(S1s, lbl)), 4), "ch": round(float(calinski_harabasz_score(S1s, lbl)), 2)})

    K = 5
    km = KMeans(n_clusters=K, n_init=50, random_state=42).fit(S1s)
    raw_lbl1 = km.labels_
    order_c = np.argsort([np.mean([stats_r1_list[i]["mean_rmsf"] for i in range(N) if raw_lbl1[i] == c]) for c in range(K)])
    remap = {int(old): int(new) for new, old in enumerate(order_c)}
    lbl1 = np.array([remap[int(c)] for c in raw_lbl1])
    lbl2 = np.array([remap[int(c)] for c in km.predict(S2s)])
    lbl3 = np.array([remap[int(c)] for c in km.predict(S3s)])

    repro = {
        "R1_vs_R2": {"acc": round(float(accuracy_score(lbl1, lbl2)), 4), "ari": round(float(adjusted_rand_score(lbl1, lbl2)), 4), "nmi": round(float(normalized_mutual_info_score(lbl1, lbl2)), 4)},
        "R1_vs_R3": {"acc": round(float(accuracy_score(lbl1, lbl3)), 4), "ari": round(float(adjusted_rand_score(lbl1, lbl3)), 4), "nmi": round(float(normalized_mutual_info_score(lbl1, lbl3)), 4)},
        "R2_vs_R3": {"acc": round(float(accuracy_score(lbl2, lbl3)), 4), "ari": round(float(adjusted_rand_score(lbl2, lbl3)), 4), "nmi": round(float(normalized_mutual_info_score(lbl2, lbl3)), 4)},
    }

    # Cluster profiles & GO/EC enrichment
    cluster_profiles = []
    for c in range(K):
        idxs = [i for i in range(N) if lbl1[i] == c]
        cluster_profiles.append({
            "cluster": c,
            "count": len(idxs),
            "mean_rmsf": round(float(np.mean([stats_r1_list[i]["mean_rmsf"] for i in idxs])), 2),
            "pc13_pct": round(float(np.mean([stats_r1_list[i]["pc13_pct"] for i in idxs])), 1),
            "lpf2_pct": round(float(np.mean([stats_r1_list[i]["lpf2_pct"] for i in idxs])), 1),
            "hinge_ratio": round(float(np.mean([stats_r1_list[i]["hinge_ratio"] for i in idxs])), 2),
            "mid_term": round(float(np.mean([stats_r1_list[i]["mid_term"] for i in idxs])), 2),
            "dccm_p5": round(float(np.mean([stats_r1_list[i]["dccm_p5"] for i in idxs])), 2),
            "sword_multi_pct": round(100.0 * float(np.mean([items[i]["sword_multi"] for i in idxs])), 1),
            "enzyme_pct": round(100.0 * float(np.mean([1 if items[i].get("is_enzyme") else 0 for i in idxs])), 1),
        })

    # Enrichment of top GO-MF terms and EC classes across motion clusters
    gof_counts = Counter(g["term"] for it in items for g in it.get("go_f", []))
    top_gof = [t for t, cnt in gof_counts.most_common(25) if cnt >= 12]
    enr_tests = []
    for c in range(K):
        in_c = np.array([lbl1[i] == c for i in range(N)])
        for term in top_gof:
            has_t = np.array([any(g["term"] == term for g in items[i].get("go_f", [])) for i in range(N)])
            a = int((in_c & has_t).sum())
            b = int((in_c & ~has_t).sum())
            cc = int((~in_c & has_t).sum())
            d = int((~in_c & ~has_t).sum())
            odds, pval = fisher_exact([[a, b], [cc, d]], alternative="greater")
            enr_tests.append({"cluster": c, "term": term, "in_cluster": a, "total_term": a + cc, "odds": round(float(odds), 2), "p": float(pval)})
    qvals = bh_fdr([e["p"] for e in enr_tests])
    for e, q in zip(enr_tests, qvals):
        e["q_fdr"] = round(q, 5)
    sig_enr = sorted([e for e in enr_tests if e["q_fdr"] < 0.10], key=lambda x: x["q_fdr"])[:20]

    # --- 2. Direct Space Alignment (Linear CKA) ---
    # Binary GO-MF matrix for top 50 terms
    top50_go = [t for t, _ in gof_counts.most_common(50)]
    X_go = np.array([[1.0 if any(g["term"] == t for g in it.get("go_f", [])) else 0.0 for t in top50_go] for it in items], dtype=np.float32)
    cka_mat = {
        "Seq_vs_Static": round(linear_cka(X_esm, X_stat), 4),
        "Seq_vs_DynR1": round(linear_cka(X_esm, X_dyn), 4),
        "Static_vs_DynR1": round(linear_cka(X_stat, X_dyn), 4),
        "DynR1_vs_DynR2": round(linear_cka(S1, S2), 4),
        "Seq_vs_GO": round(linear_cka(X_esm, X_go), 4),
        "Static_vs_GO": round(linear_cka(X_stat, X_go), 4),
        "DynR1_vs_GO": round(linear_cka(X_dyn, X_go), 4),
    }

    # --- 3. 10-Fold Stratified CV Cross-Modal Classification (5 seeds) ---
    views = {
        "Sequence (ESM-2)": X_esm,
        "Static (D_bar)": X_stat,
        "Pure Dynamics (R1)": X_dyn,
        "Full Video (Stat+Dyn)": X_vid,
        "All Fusion (Vid+ESM2)": X_all,
    }
    tasks_out = {}

    def run_named_task(tname, idxs, y, is_bin, skip_views=()):
        print(f"  Running 10-fold CV (5 seeds): {tname} (N={len(idxs)}, classes={len(np.unique(y))})", flush=True)
        res = {}
        for vname, Xv in views.items():
            if vname in skip_views:
                continue
            res[vname] = eval_10fold_multiseed(Xv[idxs], y, is_binary=is_bin)
        tasks_out[tname] = {"n": len(idxs), "is_binary": is_bin, "views": res}

    # Structure tasks
    cath_main = ["Alpha Beta", "Mainly Alpha", "Mainly Beta"]
    idx_cath = [i for i, it in enumerate(items) if it["cath"] in cath_main]
    run_named_task("CATH_3class", idx_cath, np.array([cath_main.index(items[i]["cath"]) for i in idx_cath]), False)

    ecod_c = Counter(it["ecod"] for it in items)
    top8_ecod = [k for k, v in ecod_c.most_common(8) if v >= 30]
    idx_ecod = [i for i, it in enumerate(items) if it["ecod"] in top8_ecod]
    run_named_task("ECOD_top8", idx_ecod, np.array([top8_ecod.index(items[i]["ecod"]) for i in idx_ecod]), False)

    run_named_task("SWORD_binary", list(range(N)), np.array([it["sword_multi"] for it in items]), True)

    # Function tasks
    idx_enz = [i for i, it in enumerate(items) if it.get("ec_top") not in (None, "Unknown")]
    run_named_task("Enzyme_binary", idx_enz, np.array([1 if items[i]["is_enzyme"] else 0 for i in idx_enz]), True)

    ec_top6 = ["EC1_Oxidoreductases", "EC2_Transferases", "EC3_Hydrolases", "EC4_Lyases", "EC5_Isomerases", "EC6_Ligases"]
    idx_ec6 = [i for i, it in enumerate(items) if it.get("ec_top") in ec_top6]
    if len(idx_ec6) >= 60:
        run_named_task("EC_6class", idx_ec6, np.array([ec_top6.index(items[i]["ec_top"]) for i in idx_ec6]), False)

    for term in ["ATP binding", "RNA binding", "DNA binding", "zinc ion binding"]:
        y_t = np.array([1 if any(g["term"] == term for g in it.get("go_f", [])) else 0 for it in items])
        if y_t.sum() >= 25:
            run_named_task(f"GO_{term.replace(' ', '_')}", list(range(N)), y_t, True)

    # Motion Cluster predicted from Sequence & Static Structure (skipping Pure Dynamics/Video to avoid target leakage!)
    run_named_task("MotionCluster_5class", list(range(N)), lbl1, False, skip_views=("Pure Dynamics (R1)", "Full Video (Stat+Dyn)", "All Fusion (Vid+ESM2)"))

    # Orthogonality NMI/ARI
    ortho = {
        "Motion_vs_CATH": {"nmi": round(float(normalized_mutual_info_score([items[i]["cath"] for i in idx_cath], lbl1[idx_cath])), 4), "ari": round(float(adjusted_rand_score([items[i]["cath"] for i in idx_cath], lbl1[idx_cath])), 4)},
        "Motion_vs_SWORD": {"nmi": round(float(normalized_mutual_info_score([it["sword_multi"] for it in items], lbl1)), 4), "ari": round(float(adjusted_rand_score([it["sword_multi"] for it in items], lbl1)), 4)},
        "Motion_vs_Enzyme": {"nmi": round(float(normalized_mutual_info_score([1 if items[i]["is_enzyme"] else 0 for i in idx_enz], lbl1[idx_enz])), 4), "ari": round(float(adjusted_rand_score([1 if items[i]["is_enzyme"] else 0 for i in idx_enz], lbl1[idx_enz])), 4)},
    }

    payload = {
        "n_proteins": N,
        "cka": cka_mat,
        "k_selection": k_sel,
        "reproducibility": repro,
        "orthogonality": ortho,
        "cluster_profiles": cluster_profiles,
        "go_enrichment_fdr10": sig_enr,
        "tasks_10fold_5seeds": tasks_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Study 1 — Full ATLAS Non-Redundant Report (N = {N}, 10-Fold CV × 5 Seeds)",
        "",
        "## 1. Direct Space Alignment (Linear CKA)",
        "```json",
        json.dumps(cka_mat, indent=2),
        "```",
        "",
        "## 2. Unsupervised Motion Taxonomy (K=5) & Cross-Replicate Reproducibility (R1 vs R2 vs R3)",
        f"- **Reproducibility:** `R1 vs R2`: Acc={repro['R1_vs_R2']['acc']}, ARI={repro['R1_vs_R2']['ari']}, NMI={repro['R1_vs_R2']['nmi']} | `R1 vs R3`: Acc={repro['R1_vs_R3']['acc']}, ARI={repro['R1_vs_R3']['ari']} | `R2 vs R3`: Acc={repro['R2_vs_R3']['acc']}, ARI={repro['R2_vs_R3']['ari']}",
        f"- **Orthogonality:** `Motion vs CATH`: NMI={ortho['Motion_vs_CATH']['nmi']} | `Motion vs SWORD`: NMI={ortho['Motion_vs_SWORD']['nmi']} | `Motion vs Enzyme`: NMI={ortho['Motion_vs_Enzyme']['nmi']}",
        "",
        "| Cluster | N | RMSF (Å) | PC1–3 (%) | LPF 2ns (%) | Hinge | Mid/Term | DCCM p5 | ≥2-Dom (%) | Enzyme (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cp in cluster_profiles:
        lines.append(f"| C{cp['cluster']} | {cp['count']} | {cp['mean_rmsf']} | {cp['pc13_pct']} | {cp['lpf2_pct']} | {cp['hinge_ratio']} | {cp['mid_term']} | {cp['dccm_p5']} | {cp['sword_multi_pct']} | {cp['enzyme_pct']} |")

    lines.append("\n## 3. Functional Enrichment (GO-MF, FDR q < 0.10)")
    if sig_enr:
        lines.append("| Cluster | GO-MF Term | In Cluster / Total | Odds | p-val | q-FDR |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for e in sig_enr:
            lines.append(f"| C{e['cluster']} | {e['term']} | {e['in_cluster']}/{e['total_term']} | {e['odds']} | {e['p']:.2e} | {e['q_fdr']:.4f} |")
    else:
        lines.append("No terms below FDR 0.10.")

    lines.append("\n## 4. 10-Fold Stratified CV Cross-Modal Results (5 Seeds Mean ± SD)")
    for tname, td in tasks_out.items():
        lines.append(f"\n### {tname} (N={td['n']})")
        lines.append("| View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |")
        lines.append("|---|---|---:|---|---:|---:|")
        for vn, m in td["views"].items():
            lines.append(f"| `{vn}` | {m['metric']} | **{m['mean']:.4f} ± {m['sd']:.4f}** | [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] | {m['bal_acc']:.4f} | {m['chance']:.4f} |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full Study 1 report -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
