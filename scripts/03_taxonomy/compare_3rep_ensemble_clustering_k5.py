"""Study 1 — K=5 Clustering Using All 3 Replicates (300 ns Ensemble) vs. Single Replicates (R1, R2, R3).

Compares:
  A) Single-replicate fits: R1-only, R2-only, R3-only (100 ns each).
  B) 3-Replicate Mean-Signature fit: S_mean = (S1 + S2 + S3) / 3 (300 ns denoised per protein).
  C) 3-Replicate Pooled fit: KMeans fitted on all 3*N = 3,204 trajectories simultaneously.
Reports Silhouette, Davies-Bouldin, agreement against every individual replicate, physical profiles,
and BH-FDR GO/EC enrichment.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
ROOT = SCRIPT_DIR.parents[2] / "caid_baseline"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"
GO_EC_JSON = ROOT / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"
SIG_CACHE = CACHE_DIR / "sig16_r123_nr1068.npz"

OUT_JSON = STUDY_DIR / "results" / "study1_k5_3rep_ensemble.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_K5_3REP_ENSEMBLE_REPORT.md"

sys.path.insert(0, str(SCRIPT_DIR))
from analyze_k_taxonomy_1068 import run_enrichment  # noqa: E402

K = 5


def fit_ordered(S: np.ndarray, k: int = 5):
    sc = StandardScaler().fit(S)
    Ss = sc.transform(S)
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Ss)
    raw = km.labels_
    rmsf = np.expm1(S[:, 0])
    order = np.argsort([float(np.mean(rmsf[raw == c])) for c in range(k)])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    lbl = np.array([remap[int(c)] for c in raw])
    return sc, km, remap, lbl, Ss


def predict_ordered(sc, km, remap, S: np.ndarray):
    return np.array([remap[int(c)] for c in km.predict(sc.transform(S))])


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    go_ec_map = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))
    items = [{**it, **go_ec_map.get(it["pid"], {})} for it in manifest]
    N = len(items)

    blob = np.load(SIG_CACHE, allow_pickle=True)
    S1, S2, S3 = blob["S1"], blob["S2"], blob["S3"]
    S_mean = (S1 + S2 + S3) / 3.0
    S_pool = np.concatenate([S1, S2, S3], axis=0)

    # Individual fits
    sc1, km1, rm1, l1, S1s = fit_ordered(S1, K)
    sc2, km2, rm2, l2, S2s = fit_ordered(S2, K)
    sc3, km3, rm3, l3, S3s = fit_ordered(S3, K)

    # Ensemble A: 3-rep mean signature per protein (300 ns effective)
    sc_m, km_m, rm_m, l_mean, Sms = fit_ordered(S_mean, K)
    # Project each individual replicate onto the 3-rep mean model
    l1_on_m = predict_ordered(sc_m, km_m, rm_m, S1)
    l2_on_m = predict_ordered(sc_m, km_m, rm_m, S2)
    l3_on_m = predict_ordered(sc_m, km_m, rm_m, S3)

    # Ensemble B: Pooled 3*N = 3,204 trajectories
    sc_p, km_p, rm_p, l_pool, Sps = fit_ordered(S_pool, K)
    l1_p, l2_p, l3_p = l_pool[:N], l_pool[N:2 * N], l_pool[2 * N:]
    l_mean_on_p = predict_ordered(sc_p, km_p, rm_p, S_mean)

    # Internal quality comparison
    quality = {
        "R1_only (100ns)": {"sil": round(float(silhouette_score(S1s, l1)), 4), "ch": round(float(calinski_harabasz_score(S1s, l1)), 1), "db": round(float(davies_bouldin_score(S1s, l1)), 3)},
        "R2_only (100ns)": {"sil": round(float(silhouette_score(S2s, l2)), 4), "ch": round(float(calinski_harabasz_score(S2s, l2)), 1), "db": round(float(davies_bouldin_score(S2s, l2)), 3)},
        "R3_only (100ns)": {"sil": round(float(silhouette_score(S3s, l3)), 4), "ch": round(float(calinski_harabasz_score(S3s, l3)), 1), "db": round(float(davies_bouldin_score(S3s, l3)), 3)},
        "3Rep_Mean (300ns)": {"sil": round(float(silhouette_score(Sms, l_mean)), 4), "ch": round(float(calinski_harabasz_score(Sms, l_mean)), 1), "db": round(float(davies_bouldin_score(Sms, l_mean)), 3)},
        "3Rep_Pooled (3204 traj)": {"sil": round(float(silhouette_score(Sps, l_pool)), 4), "ch": round(float(calinski_harabasz_score(Sps, l_pool)), 1), "db": round(float(davies_bouldin_score(Sps, l_pool)), 3)},
    }

    # Agreement of 3Rep_Mean against each individual replicate (both independent fit and projected)
    def comp(a, b):
        return {
            "acc": round(float(accuracy_score(a, b)), 4),
            "adj1": round(float(np.mean(np.abs(a - b) <= 1)), 4),
            "ari": round(float(adjusted_rand_score(a, b)), 4),
            "nmi": round(float(normalized_mutual_info_score(a, b)), 4),
        }

    agreements = {
        "3RepMean_vs_IndR1": comp(l_mean, l1),
        "3RepMean_vs_IndR2": comp(l_mean, l2),
        "3RepMean_vs_IndR3": comp(l_mean, l3),
        "3RepMean_vs_ProjR1": comp(l_mean, l1_on_m),
        "3RepMean_vs_ProjR2": comp(l_mean, l2_on_m),
        "3RepMean_vs_ProjR3": comp(l_mean, l3_on_m),
        "3RepMean_vs_PooledMean": comp(l_mean, l_mean_on_p),
        "Pooled_R1_vs_R2": comp(l1_p, l2_p),
        "Pooled_R1_vs_R3": comp(l1_p, l3_p),
        "Pooled_R2_vs_R3": comp(l2_p, l3_p),
    }

    # Profiles for 3Rep_Mean
    profiles_mean = []
    for c in range(K):
        idxs = np.where(l_mean == c)[0]
        profiles_mean.append({
            "cluster": c,
            "n": int(len(idxs)),
            "pct": round(100.0 * len(idxs) / N, 1),
            "rmsf": round(float(np.expm1(S_mean[idxs, 0]).mean()), 2),
            "pc13_pct": round(100.0 * float(S_mean[idxs, 12].mean()), 1),
            "lpf2_pct": round(100.0 * float(S_mean[idxs, 8].mean()), 1),
            "hinge": round(float(S_mean[idxs, 6].mean()), 2),
            "mid_term": round(float(S_mean[idxs, 4].mean()), 2),
            "dccm_p5": round(float(S_mean[idxs, 14].mean()), 2),
            "sword_multi_pct": round(100.0 * float(np.mean([items[i]["sword_multi"] for i in idxs])), 1),
            "enzyme_pct": round(100.0 * float(np.mean([1 if items[i].get("is_enzyme") else 0 for i in idxs])), 1),
        })

    # Functional enrichment on 3Rep_Mean (denoised!)
    enr_mean = []
    for field in ["go_f", "go_p", "go_c", "ec_top"]:
        enr_mean.extend(run_enrichment(items, l_mean, K, field))

    # Confusion matrix: 3RepMean (rows) vs IndR1 (cols)
    cm_m_r1 = confusion_matrix(l_mean, l1, labels=list(range(K)))

    payload = {
        "quality": quality,
        "agreements": agreements,
        "profiles_3rep_mean": profiles_mean,
        "enrichment_3rep_mean_fdr10": enr_mean,
        "cm_3rep_mean_vs_ind_r1": cm_m_r1.tolist(),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Study 1 — K = 5 Clustering with All 3 Replicates (300 ns Ensemble) vs. Individual Replicates (N = {N})",
        "",
        "## 1. Internal Clustering Quality (Single 100 ns vs. 3-Replicate 300 ns Ensemble)",
        "| Strategy | Silhouette ↑ | Calinski–Harabasz ↑ | Davies–Bouldin ↓ |",
        "|---|---:|---:|---:|",
    ]
    for kname, q in quality.items():
        lines.append(f"| **{kname}** | {q['sil']:.4f} | {q['ch']:.1f} | {q['db']:.3f} |")

    lines.extend([
        "",
        "## 2. Agreement: 3-Replicate Ensemble vs. Each Individual Replicate",
        "| Comparison | Exact Acc | Adjacent (±1) Acc | ARI | NMI |",
        "|---|---:|---:|---:|---:|",
    ])
    for cname, m in agreements.items():
        lines.append(f"| **{cname}** | {100*m['acc']:.1f}% | {100*m['adj1']:.1f}% | {m['ari']:.4f} | {m['nmi']:.4f} |")

    lines.extend([
        "",
        "## 3. Physical Profiles of the 3-Replicate Ensemble Taxonomy (K = 5, 300 ns per protein)",
        "| Cluster | N (%) | RMSF (Å) | PC1–3 (%) | LPF 2ns (%) | Hinge | Mid/Term | DCCM p5 | ≥2-Dom (%) | Enzyme (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in profiles_mean:
        lines.append(
            f"| **C{p['cluster']}** | {p['n']} ({p['pct']}%) | {p['rmsf']} | {p['pc13_pct']} | {p['lpf2_pct']} | "
            f"{p['hinge']} | {p['mid_term']} | {p['dccm_p5']} | {p['sword_multi_pct']} | {p['enzyme_pct']} |"
        )

    lines.append("\n## 4. Significant Functional Enrichments on 3-Replicate Ensemble (FDR < 0.10)")
    if enr_mean:
        lines.append("| Cluster | Ontology | Term | In Cluster / Total | Odds | p-val | q-FDR |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for e in enr_mean:
            lines.append(f"| C{e['cluster']} | {e['ontology']} | {e['term']} | {e['in_cluster']}/{e['total_term']} | {e['odds']} | {e['p']:.2e} | {e['q_fdr']:.4f} |")
    else:
        lines.append("No terms below FDR 0.10.")

    lines.extend([
        "",
        "## 5. Confusion Matrix: 3-Rep Ensemble (rows) vs. Individual R1 Fit (cols)",
        "| 3RepMean \\ IndR1 | C0 | C1 | C2 | C3 | C4 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i in range(K):
        tot = cm_m_r1[i].sum()
        cells = [f"{cm_m_r1[i, j]} ({100*cm_m_r1[i, j]/tot:.0f}%)" for j in range(K)]
        lines.append(f"| **C{i}** (N={tot}) | " + " | ".join(cells) + " |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
