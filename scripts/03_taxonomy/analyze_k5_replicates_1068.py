"""Study 1 — K=5 Cross-Replicate Stability, Confusion Matrices (R1/R2/R3), and Independent-Fit Check.

Uses the cached sig16_r123_nr1068.npz (runs in ~2 seconds on CPU).
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
ROOT = SCRIPT_DIR.parents[2] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
GO_EC_JSON = ROOT / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"
SIG_CACHE = CACHE_DIR / "sig16_r123_nr1068.npz"

OUT_JSON = STUDY_DIR / "results" / "study1_k5_replicates.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_K5_REPLICATES_REPORT.md"

K = 5
NAMES = [
    "C0_Rigid",
    "C1_MildTerm",
    "C2_InterDom",
    "C3_LargeTerm",
    "C4_ExtremeHinge",
]


def fit_ordered_kmeans(S: np.ndarray, rmsf_ref: np.ndarray, k: int = 5):
    sc = StandardScaler().fit(S)
    Ss = sc.transform(S)
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Ss)
    raw = km.labels_
    order = np.argsort([float(np.mean(rmsf_ref[raw == c])) for c in range(k)])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    lbl = np.array([remap[int(c)] for c in raw])
    return sc, km, remap, lbl


def predict_ordered(sc, km, remap, S: np.ndarray) -> np.ndarray:
    raw = km.predict(sc.transform(S))
    return np.array([remap[int(c)] for c in raw])


def adjacent_acc(y1: np.ndarray, y2: np.ndarray) -> float:
    return float(np.mean(np.abs(y1 - y2) <= 1))


def extreme_jump_rate(y1: np.ndarray, y2: np.ndarray) -> float:
    return float(np.mean(np.abs(y1 - y2) >= 3))


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    go_ec_map = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))
    items = [{**it, **go_ec_map.get(it["pid"], {})} for it in manifest]
    N = len(items)

    blob = np.load(SIG_CACHE, allow_pickle=True)
    S1, S2, S3 = blob["S1"], blob["S2"], blob["S3"]
    stats_r1 = json.loads(str(blob["stats_r1_json"]))
    # Note: S[:, 0] is log1p(mean_rmsf)
    rmsf1 = np.expm1(S1[:, 0])
    rmsf2 = np.expm1(S2[:, 0])
    rmsf3 = np.expm1(S3[:, 0])

    # 1. Fixed-model projection: fit on R1, project R2 & R3
    sc1, km1, remap1, l1 = fit_ordered_kmeans(S1, rmsf1, K)
    l2_proj = predict_ordered(sc1, km1, remap1, S2)
    l3_proj = predict_ordered(sc1, km1, remap1, S3)

    cm_12 = confusion_matrix(l1, l2_proj, labels=list(range(K)))
    cm_13 = confusion_matrix(l1, l3_proj, labels=list(range(K)))
    cm_23 = confusion_matrix(l2_proj, l3_proj, labels=list(range(K)))

    proj_metrics = {
        "R1_vs_R2": {
            "acc": round(float(accuracy_score(l1, l2_proj)), 4),
            "adj1_acc": round(adjacent_acc(l1, l2_proj), 4),
            "jump3_rate": round(extreme_jump_rate(l1, l2_proj), 4),
            "ari": round(float(adjusted_rand_score(l1, l2_proj)), 4),
            "nmi": round(float(normalized_mutual_info_score(l1, l2_proj)), 4),
            "cm": cm_12.tolist(),
        },
        "R1_vs_R3": {
            "acc": round(float(accuracy_score(l1, l3_proj)), 4),
            "adj1_acc": round(adjacent_acc(l1, l3_proj), 4),
            "jump3_rate": round(extreme_jump_rate(l1, l3_proj), 4),
            "ari": round(float(adjusted_rand_score(l1, l3_proj)), 4),
            "nmi": round(float(normalized_mutual_info_score(l1, l3_proj)), 4),
            "cm": cm_13.tolist(),
        },
        "R2_vs_R3": {
            "acc": round(float(accuracy_score(l2_proj, l3_proj)), 4),
            "adj1_acc": round(adjacent_acc(l2_proj, l3_proj), 4),
            "jump3_rate": round(extreme_jump_rate(l2_proj, l3_proj), 4),
            "ari": round(float(adjusted_rand_score(l2_proj, l3_proj)), 4),
            "nmi": round(float(normalized_mutual_info_score(l2_proj, l3_proj)), 4),
            "cm": cm_23.tolist(),
        },
    }

    # 3-replicate consensus per protein
    unanimous = int(np.sum((l1 == l2_proj) & (l2_proj == l3_proj)))
    majority_2of3 = int(np.sum((l1 == l2_proj) | (l1 == l3_proj) | (l2_proj == l3_proj)))
    all_diff = N - majority_2of3

    # 2. Independent KMeans fits on R1, R2, R3 separately
    _, _, _, l2_ind = fit_ordered_kmeans(S2, rmsf2, K)
    _, _, _, l3_ind = fit_ordered_kmeans(S3, rmsf3, K)

    ind_agreement = {
        "IndR1_vs_IndR2": {"acc": round(float(accuracy_score(l1, l2_ind)), 4), "ari": round(float(adjusted_rand_score(l1, l2_ind)), 4), "nmi": round(float(normalized_mutual_info_score(l1, l2_ind)), 4)},
        "IndR1_vs_IndR3": {"acc": round(float(accuracy_score(l1, l3_ind)), 4), "ari": round(float(adjusted_rand_score(l1, l3_ind)), 4), "nmi": round(float(normalized_mutual_info_score(l1, l3_ind)), 4)},
        "IndR2_vs_IndR3": {"acc": round(float(accuracy_score(l2_ind, l3_ind)), 4), "ari": round(float(adjusted_rand_score(l2_ind, l3_ind)), 4), "nmi": round(float(normalized_mutual_info_score(l2_ind, l3_ind)), 4)},
    }

    # Compare physical profiles of independent fits (R1, R2, R3)
    def summarize_profiles(S_raw: np.ndarray, lbl: np.ndarray):
        profs = []
        for c in range(K):
            idxs = np.where(lbl == c)[0]
            # sig16 indices: 0=log1p(mean_r), 4=mid_term, 6=hinge_ratio, 12=pc13, 8=lpf2
            profs.append({
                "cluster": c,
                "n": int(len(idxs)),
                "rmsf": round(float(np.expm1(S_raw[idxs, 0]).mean()), 2),
                "pc13_pct": round(100.0 * float(S_raw[idxs, 12].mean()), 1),
                "hinge": round(float(S_raw[idxs, 6].mean()), 2),
                "mid_term": round(float(S_raw[idxs, 4].mean()), 2),
                "sword_multi_pct": round(100.0 * float(np.mean([items[i]["sword_multi"] for i in idxs])), 1),
                "enzyme_pct": round(100.0 * float(np.mean([1 if items[i].get("is_enzyme") else 0 for i in idxs])), 1),
            })
        return profs

    ind_profiles = {
        "R1": summarize_profiles(S1, l1),
        "R2": summarize_profiles(S2, l2_ind),
        "R3": summarize_profiles(S3, l3_ind),
    }

    # Per-cluster retention rate (recall across R2 & R3 when fitted on R1)
    per_cluster_ret = []
    for c in range(K):
        m = l1 == c
        r12 = float(np.mean(l2_proj[m] == c))
        r13 = float(np.mean(l3_proj[m] == c))
        adj12 = float(np.mean(np.abs(l2_proj[m] - c) <= 1))
        adj13 = float(np.mean(np.abs(l3_proj[m] - c) <= 1))
        per_cluster_ret.append({
            "cluster": c,
            "name": NAMES[c],
            "n_r1": int(m.sum()),
            "exact_mean_pct": round(50.0 * (r12 + r13), 1),
            "adj1_mean_pct": round(50.0 * (adj12 + adj13), 1),
        })

    payload = {
        "k": K,
        "n_proteins": N,
        "projection_metrics": proj_metrics,
        "consensus_3rep": {
            "unanimous_3of3": unanimous,
            "unanimous_pct": round(100.0 * unanimous / N, 1),
            "majority_at_least_2of3": majority_2of3,
            "majority_pct": round(100.0 * majority_2of3 / N, 1),
            "all_different": all_diff,
            "all_different_pct": round(100.0 * all_diff / N, 1),
        },
        "per_cluster_retention": per_cluster_ret,
        "independent_fit_agreement": ind_agreement,
        "independent_fit_profiles": ind_profiles,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Study 1 — K = {K} Cross-Replicate Stability & Confusion Matrices (N = {N})",
        "",
        "## 1. Fixed-Model Projection (Fitted on R1, Evaluated on R2 and R3 Without Refitting)",
        "| Pair | Exact Acc | Adjacent (±1) Acc | Extreme Jump (≥3) | ARI | NMI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair, m in proj_metrics.items():
        lines.append(
            f"| **{pair}** | {100*m['acc']:.1f}% | **{100*m['adj1_acc']:.1f}%** | {100*m['jump3_rate']:.2f}% | {m['ari']:.4f} | {m['nmi']:.4f} |"
        )

    lines.extend([
        "",
        f"- **3-Replicate Consensus per protein:** **{unanimous}/{N} ({100*unanimous/N:.1f}%)** unanimous (`3/3` identical), **{majority_2of3}/{N} ({100*majority_2of3/N:.1f}%)** with majority consensus (`≥2/3`), only **{all_diff}/{N} ({100*all_diff/N:.1f}%)** assigned 3 different labels.",
        "",
        "## 2. Confusion Matrix: R1 (rows) vs. R2 Projected (cols) — Counts (Row %)",
        "| R1 \\ R2 | C0 (Rigid) | C1 (MildTerm) | C2 (InterDom) | C3 (LargeTerm) | C4 (Extreme) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i in range(K):
        tot = cm_12[i].sum()
        cells = [f"{cm_12[i, j]} ({100*cm_12[i, j]/tot:.0f}%)" for j in range(K)]
        lines.append(f"| **C{i}** (N={tot}) | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Confusion Matrix: R1 (rows) vs. R3 Projected (cols) — Counts (Row %)",
        "| R1 \\ R3 | C0 (Rigid) | C1 (MildTerm) | C2 (InterDom) | C3 (LargeTerm) | C4 (Extreme) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i in range(K):
        tot = cm_13[i].sum()
        cells = [f"{cm_13[i, j]} ({100*cm_13[i, j]/tot:.0f}%)" for j in range(K)]
        lines.append(f"| **C{i}** (N={tot}) | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 4. Per-Cluster Retention (R1 → R2 & R3 Average)",
        "| Cluster | N (R1) | Exact Match (%) | Same or Adjacent (±1) (%) |",
        "|---|---:|---:|---:|",
    ])
    for pc in per_cluster_ret:
        lines.append(f"| **{pc['name']}** | {pc['n_r1']} | {pc['exact_mean_pct']:.1f}% | {pc['adj1_mean_pct']:.1f}% |")

    lines.extend([
        "",
        "## 5. Independent K-Means Fit on Each Replicate (R1 vs. R2 vs. R3 Separately)",
        "| Independent Pair | Exact Acc | ARI | NMI |",
        "|---|---:|---:|---:|",
    ])
    for pair, m in ind_agreement.items():
        lines.append(f"| **{pair}** | {100*m['acc']:.1f}% | {m['ari']:.4f} | {m['nmi']:.4f} |")

    lines.extend([
        "",
        "### Physical Profile Consistency Across Independent Fits (R1 / R2 / R3)",
        "| Cluster | N (R1 / R2 / R3) | RMSF Å (R1 / R2 / R3) | Hinge (R1 / R2 / R3) | Mid/Term (R1 / R2 / R3) | ≥2-Dom % (R1 / R2 / R3) | Enzyme % (R1 / R2 / R3) |",
        "|---|---|---|---|---|---|---|",
    ])
    for c in range(K):
        p1, p2, p3 = ind_profiles["R1"][c], ind_profiles["R2"][c], ind_profiles["R3"][c]
        lines.append(
            f"| **C{c}** | {p1['n']} / {p2['n']} / {p3['n']} | "
            f"{p1['rmsf']} / {p2['rmsf']} / {p3['rmsf']} | "
            f"{p1['hinge']} / {p2['hinge']} / {p3['hinge']} | "
            f"{p1['mid_term']} / {p2['mid_term']} / {p3['mid_term']} | "
            f"{p1['sword_multi_pct']} / {p2['sword_multi_pct']} / {p3['sword_multi_pct']} | "
            f"{p1['enzyme_pct']} / {p2['enzyme_pct']} / {p3['enzyme_pct']} |"
        )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
