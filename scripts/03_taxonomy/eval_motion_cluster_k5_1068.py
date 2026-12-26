"""Study 1 — 10-Fold CV × 5 Seeds Prediction of K=5 Motion Taxonomy from Sequence (ESM-2) & Static Structure (D_bar).

Evaluates both:
  1. Single-replicate K=5 labels (R1) — directly comparable to Study 1 main table.
  2. 3-replicate ensemble K=5 labels (mean signature of R1+R2+R3) — denoised intrinsic dynamical regime.
Also caches X_stat and X_dyn (R1) to nr1068_cache/feat_stat_dyn_r1_nr1068.npz for fast future analyses.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
ROOT = SCRIPT_DIR.parents[2] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
SIG_CACHE = CACHE_DIR / "sig16_r123_nr1068.npz"
FEAT_CACHE = CACHE_DIR / "feat_stat_dyn_r1_nr1068.npz"
ESM2_CACHE = CACHE_DIR / "esm2_150m_nr1068.npy"

OUT_JSON = STUDY_DIR / "results" / "study1_k5_prediction.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_K5_PREDICTION_REPORT.md"

sys.path.insert(0, str(SCRIPT_DIR))
from run_study1_full_atlas1068 import eval_10fold_multiseed, extract_rep_features  # noqa: E402


def load_or_extract_r1_feats(manifest: list[dict]):
    if FEAT_CACHE.exists():
        b = np.load(FEAT_CACHE)
        if b["X_stat"].shape[0] == len(manifest):
            print(f"Loaded cached R1 static/dyn features from {FEAT_CACHE}", flush=True)
            return b["X_stat"], b["X_dyn"]
    print(f"Extracting R1 static & dynamic tabular features for {len(manifest)} proteins...", flush=True)
    xs, xd = [], []
    for i, it in enumerate(manifest):
        blob = np.load(CACHE_DIR / f"{it['pid']}.npz")
        d1, s1, _, _ = extract_rep_features(blob["xyz_r1"], blob["rmsf_r1"], need_static=True)
        xs.append(s1)
        xd.append(d1)
        if (i + 1) % 250 == 0 or i + 1 == len(manifest):
            print(f"  R1 feats [{i + 1}/{len(manifest)}]", flush=True)
    X_stat = np.stack(xs, axis=0).astype(np.float32)
    X_dyn = np.stack(xd, axis=0).astype(np.float32)
    np.savez_compressed(FEAT_CACHE, X_stat=X_stat, X_dyn=X_dyn)
    print(f"Saved R1 feature cache -> {FEAT_CACHE}", flush=True)
    return X_stat, X_dyn


def fit_k5_labels(S: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(S)
    km = KMeans(n_clusters=5, n_init=50, random_state=42).fit(sc.transform(S))
    raw = km.labels_
    rmsf = np.expm1(S[:, 0])
    order = np.argsort([float(np.mean(rmsf[raw == c])) for c in range(5)])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    return np.array([remap[int(c)] for c in raw])


def fold_f1_vector(X: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(X, y):
        clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=0.25, class_weight="balanced"))])
        clf.fit(X[tr], y[tr])
        preds = clf.predict(X[te])
        scores.append(float(f1_score(y[te], preds, average="macro")))
    return np.array(scores)


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    X_stat, _ = load_or_extract_r1_feats(manifest)
    X_esm = np.load(ESM2_CACHE)
    X_both = np.concatenate([X_stat, X_esm], axis=1)

    sig_blob = np.load(SIG_CACHE, allow_pickle=True)
    S1, S2, S3 = sig_blob["S1"], sig_blob["S2"], sig_blob["S3"]
    S_mean = (S1 + S2 + S3) / 3.0

    y_r1 = fit_k5_labels(S1)
    y_ens = fit_k5_labels(S_mean)

    views = {
        "Sequence (ESM-2)": X_esm,
        "Static (D_bar)": X_stat,
        "Static + Sequence (D_bar + ESM-2)": X_both,
    }

    out = {}
    for target_name, y in [
        ("MotionCluster_5class_R1", y_r1),
        ("MotionCluster_5class_3RepMean", y_ens),
    ]:
        print(f"\n=== {target_name} (counts={np.bincount(y).tolist()}) ===", flush=True)
        res = {}
        fold_vecs = {}
        for vname, Xv in views.items():
            m = eval_10fold_multiseed(Xv, y, is_binary=False)
            res[vname] = m
            fold_vecs[vname] = fold_f1_vector(Xv, y, seed=42)
            print(
                f"  {vname:34s} | Macro-F1={m['mean']:.4f} +/- {m['sd']:.4f} "
                f"CI={m['ci95']} | BalAcc={m['bal_acc']:.4f} | Chance={m['chance']:.4f}",
                flush=True,
            )
        # Paired t-tests across 10 folds
        p_stat_vs_seq = float(ttest_rel(fold_vecs["Static (D_bar)"], fold_vecs["Sequence (ESM-2)"]).pvalue)
        p_both_vs_stat = float(ttest_rel(fold_vecs["Static + Sequence (D_bar + ESM-2)"], fold_vecs["Static (D_bar)"]).pvalue)
        out[target_name] = {
            "counts": np.bincount(y).tolist(),
            "views": res,
            "paired_p_static_vs_seq": round(p_stat_vs_seq, 6),
            "paired_p_fusion_vs_static": round(p_both_vs_stat, 6),
        }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# Study 1 — Predicting K = 5 Motion Regimes from Sequence & Static Structure (N = 1,068, 10-Fold CV × 5 Seeds)",
        "",
    ]
    for tname, td in out.items():
        lines.append(f"## {tname} (Class counts: {td['counts']})")
        lines.append("| Input View | Metric | Mean ± SD | 95% CI | Bal-Acc | Random-Label Chance |")
        lines.append("|---|---|---:|---|---:|---:|")
        for vn, m in td["views"].items():
            lines.append(f"| `{vn}` | {m['metric']} | **{m['mean']:.4f} ± {m['sd']:.4f}** | [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] | {m['bal_acc']:.4f} | {m['chance']:.4f} |")
        lines.append(f"- Paired 10-fold t-test `Static vs. Sequence`: *p* = `{td['paired_p_static_vs_seq']:.2e}` | `Fusion vs. Static`: *p* = `{td['paired_p_fusion_vs_static']:.4f}`\n")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
