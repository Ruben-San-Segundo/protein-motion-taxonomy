"""Study 1 — Comprehensive K-Selection & Reproducibility Analysis (K = 2..7) on Full ATLAS NR (N = 1,068).

Evaluates for each K in [2, 3, 4, 5, 6, 7]:
  - Internal clustering quality: Silhouette, Calinski-Harabasz, Davies-Bouldin.
  - Cross-replicate reproducibility (fitted on R1, projected onto R2 & R3): Accuracy, Balanced Acc, ARI, NMI.
  - Orthogonality vs structural/functional classifications: NMI vs CATH, SWORD, Enzyme.
  - Physical cluster profiles (N, RMSF, PC1-3, LPF 2ns, Hinge, Mid/Term, DCCM p5, >=2-Dom %, Enzyme %).
  - Transition matrix (K=4 vs K=5 and K=5 vs K=6) to inspect which regimes split.
  - BH-FDR corrected Fisher exact enrichment across GO-MF, GO-BP, GO-CC, and EC classes.
"""
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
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

OUT_JSON = STUDY_DIR / "results" / "study1_k_taxonomy_comparison.json"
OUT_MD = STUDY_DIR / "results" / "STUDY1_K_TAXONOMY_COMPARISON.md"

sys.path.insert(0, str(SCRIPT_DIR))
from run_study1_full_atlas1068 import bh_fdr, extract_rep_features  # noqa: E402


def load_or_compute_signatures(manifest: list[dict]):
    if SIG_CACHE.exists():
        blob = np.load(SIG_CACHE, allow_pickle=True)
        if len(blob["pids"]) == len(manifest):
            print(f"Loaded cached sig16 R1/R2/R3 from {SIG_CACHE}", flush=True)
            stats_r1 = json.loads(str(blob["stats_r1_json"]))
            return blob["S1"], blob["S2"], blob["S3"], stats_r1

    print(f"Computing sig16 R1/R2/R3 for {len(manifest)} proteins...", flush=True)
    S1, S2, S3, stats_r1, pids = [], [], [], [], []
    for idx, it in enumerate(manifest):
        npz = CACHE_DIR / f"{it['pid']}.npz"
        blob = np.load(npz)
        _, _, sig1, st1 = extract_rep_features(blob["xyz_r1"], blob["rmsf_r1"], need_static=False)
        _, _, sig2, _ = extract_rep_features(blob["xyz_r2"], blob["rmsf_r2"], need_static=False)
        _, _, sig3, _ = extract_rep_features(blob["xyz_r3"], blob["rmsf_r3"], need_static=False)
        S1.append(sig1)
        S2.append(sig2)
        S3.append(sig3)
        stats_r1.append(st1)
        pids.append(it["pid"])
        if (idx + 1) % 200 == 0 or idx + 1 == len(manifest):
            print(f"  sig16 [{idx + 1}/{len(manifest)}]", flush=True)

    S1 = np.stack(S1, axis=0).astype(np.float32)
    S2 = np.stack(S2, axis=0).astype(np.float32)
    S3 = np.stack(S3, axis=0).astype(np.float32)
    np.savez_compressed(
        SIG_CACHE,
        pids=np.array(pids),
        S1=S1,
        S2=S2,
        S3=S3,
        stats_r1_json=json.dumps(stats_r1),
    )
    print(f"Saved sig16 cache -> {SIG_CACHE}", flush=True)
    return S1, S2, S3, stats_r1


def run_enrichment(items: list[dict], lbl: np.ndarray, K: int, field: str, top_n: int = 25, min_cnt: int = 12):
    N = len(items)
    if field == "ec_top":
        counts = Counter(it.get("ec_top") for it in items if it.get("ec_top") not in (None, "Unknown", "Non-enzyme"))
        terms = [t for t, c in counts.most_common(10) if c >= 10]
    else:
        counts = Counter(g["term"] for it in items for g in it.get(field, []))
        terms = [t for t, c in counts.most_common(top_n) if c >= min_cnt]

    tests = []
    for c in range(K):
        in_c = lbl == c
        for term in terms:
            if field == "ec_top":
                has_t = np.array([it.get("ec_top") == term for it in items])
            else:
                has_t = np.array([any(g["term"] == term for g in it.get(field, [])) for it in items])
            a = int((in_c & has_t).sum())
            b = int((in_c & ~has_t).sum())
            cc = int((~in_c & has_t).sum())
            d = int((~in_c & ~has_t).sum())
            odds, pval = fisher_exact([[a, b], [cc, d]], alternative="greater")
            tests.append({
                "ontology": field,
                "cluster": c,
                "term": term,
                "in_cluster": a,
                "total_term": a + cc,
                "odds": round(float(odds), 2),
                "p": float(pval),
            })
    if not tests:
        return []
    qvals = bh_fdr([e["p"] for e in tests])
    for e, q in zip(tests, qvals):
        e["q_fdr"] = round(q, 5)
    return sorted([e for e in tests if e["q_fdr"] < 0.10], key=lambda x: x["q_fdr"])


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    go_ec_map = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))
    items = [{**it, **go_ec_map.get(it["pid"], {})} for it in manifest]
    N = len(items)

    S1, S2, S3, stats_r1 = load_or_compute_signatures(manifest)
    scaler = StandardScaler().fit(S1)
    S1s = scaler.transform(S1)
    S2s = scaler.transform(S2)
    S3s = scaler.transform(S3)

    cath_main = ["Alpha Beta", "Mainly Alpha", "Mainly Beta"]
    idx_cath = [i for i, it in enumerate(items) if it["cath"] in cath_main]
    idx_enz = [i for i, it in enumerate(items) if it.get("ec_top") not in (None, "Unknown")]

    summary_rows = []
    details = {}
    labels_by_k = {}

    for K in range(2, 8):
        km = KMeans(n_clusters=K, n_init=50, random_state=42).fit(S1s)
        raw1 = km.labels_
        order_c = np.argsort([np.mean([stats_r1[i]["mean_rmsf"] for i in range(N) if raw1[i] == c]) for c in range(K)])
        remap = {int(old): int(new) for new, old in enumerate(order_c)}
        l1 = np.array([remap[int(c)] for c in raw1])
        l2 = np.array([remap[int(c)] for c in km.predict(S2s)])
        l3 = np.array([remap[int(c)] for c in km.predict(S3s)])
        labels_by_k[K] = l1

        sil = float(silhouette_score(S1s, l1))
        ch = float(calinski_harabasz_score(S1s, l1))
        db = float(davies_bouldin_score(S1s, l1))

        pairs = [(l1, l2), (l1, l3), (l2, l3)]
        mean_acc = float(np.mean([accuracy_score(a, b) for a, b in pairs]))
        mean_bacc = float(np.mean([balanced_accuracy_score(a, b) for a, b in pairs]))
        mean_ari = float(np.mean([adjusted_rand_score(a, b) for a, b in pairs]))
        mean_nmi = float(np.mean([normalized_mutual_info_score(a, b) for a, b in pairs]))

        nmi_cath = float(normalized_mutual_info_score([items[i]["cath"] for i in idx_cath], l1[idx_cath]))
        nmi_sword = float(normalized_mutual_info_score([it["sword_multi"] for it in items], l1))
        nmi_enz = float(normalized_mutual_info_score([1 if items[i]["is_enzyme"] else 0 for i in idx_enz], l1[idx_enz]))

        profiles = []
        for c in range(K):
            idxs = [i for i in range(N) if l1[i] == c]
            profiles.append({
                "cluster": c,
                "count": len(idxs),
                "pct": round(100.0 * len(idxs) / N, 1),
                "mean_rmsf": round(float(np.mean([stats_r1[i]["mean_rmsf"] for i in idxs])), 2),
                "pc13_pct": round(float(np.mean([stats_r1[i]["pc13_pct"] for i in idxs])), 1),
                "lpf2_pct": round(float(np.mean([stats_r1[i]["lpf2_pct"] for i in idxs])), 1),
                "hinge_ratio": round(float(np.mean([stats_r1[i]["hinge_ratio"] for i in idxs])), 2),
                "mid_term": round(float(np.mean([stats_r1[i]["mid_term"] for i in idxs])), 2),
                "dccm_p5": round(float(np.mean([stats_r1[i]["dccm_p5"] for i in idxs])), 2),
                "sword_multi_pct": round(100.0 * float(np.mean([items[i]["sword_multi"] for i in idxs])), 1),
                "enzyme_pct": round(100.0 * float(np.mean([1 if items[i].get("is_enzyme") else 0 for i in idxs])), 1),
            })

        enr_all = []
        for field in ["go_f", "go_p", "go_c", "ec_top"]:
            enr_all.extend(run_enrichment(items, l1, K, field))

        row = {
            "k": K,
            "min_cluster_n": min(p["count"] for p in profiles),
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "davies_bouldin": round(db, 4),
            "rep_acc": round(mean_acc, 4),
            "rep_bacc": round(mean_bacc, 4),
            "rep_ari": round(mean_ari, 4),
            "rep_nmi": round(mean_nmi, 4),
            "nmi_cath": round(nmi_cath, 4),
            "nmi_sword": round(nmi_sword, 4),
            "nmi_enzyme": round(nmi_enz, 4),
            "n_sig_enr_fdr10": len(enr_all),
        }
        summary_rows.append(row)
        details[str(K)] = {
            "summary": row,
            "profiles": profiles,
            "enrichment_fdr10": enr_all,
        }
        print(
            f"K={K} | Sil={sil:.4f} | DB={db:.3f} | RepAcc={mean_acc:.3f} | RepARI={mean_ari:.3f} | "
            f"MinN={row['min_cluster_n']:3d} | SigEnr={len(enr_all)}",
            flush=True,
        )

    # Contingency matrices: K=4 -> K=5 and K=5 -> K=6
    def contingency(la, lb, ka, kb):
        mat = np.zeros((ka, kb), dtype=int)
        for a, b in zip(la, lb):
            mat[a, b] += 1
        return mat.tolist()

    cont_4_5 = contingency(labels_by_k[4], labels_by_k[5], 4, 5)
    cont_5_6 = contingency(labels_by_k[5], labels_by_k[6], 5, 6)

    out_payload = {
        "n_proteins": N,
        "summary": summary_rows,
        "details": details,
        "contingency_k4_to_k5": cont_4_5,
        "contingency_k5_to_k6": cont_5_6,
    }
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    lines = [
        f"# Study 1 — Motion Taxonomy K-Selection & Reproducibility (K = 2..7, N = {N})",
        "",
        "## 1. Global K-Selection Table (Internal Quality + R1/R2/R3 Reproducibility)",
        "| K | Min Cluster N | Silhouette ↑ | Calinski–Harabasz ↑ | Davies–Bouldin ↓ | Rep Acc (R1/R2/R3) ↑ | Rep Bal-Acc ↑ | Rep ARI ↑ | Rep NMI ↑ | NMI vs CATH | NMI vs SWORD | Sig GO/EC (FDR<0.10) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| **{r['k']}** | {r['min_cluster_n']} | {r['silhouette']:.4f} | {r['calinski_harabasz']:.1f} | "
            f"{r['davies_bouldin']:.3f} | {r['rep_acc']:.4f} | {r['rep_bacc']:.4f} | {r['rep_ari']:.4f} | "
            f"{r['rep_nmi']:.4f} | {r['nmi_cath']:.4f} | {r['nmi_sword']:.4f} | {r['n_sig_enr_fdr10']} |"
        )

    for K_show in [4, 5, 6]:
        lines.append(f"\n## 2.{K_show - 3}. Physical Profiles for K = {K_show}")
        lines.append("| Cluster | N (%) | RMSF (Å) | PC1–3 (%) | LPF 2ns (%) | Hinge | Mid/Term | DCCM p5 | ≥2-Dom (%) | Enzyme (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in details[str(K_show)]["profiles"]:
            lines.append(
                f"| C{p['cluster']} | {p['count']} ({p['pct']}%) | {p['mean_rmsf']} | {p['pc13_pct']} | "
                f"{p['lpf2_pct']} | {p['hinge_ratio']} | {p['mid_term']} | {p['dccm_p5']} | {p['sword_multi_pct']} | {p['enzyme_pct']} |"
            )
        enr = details[str(K_show)]["enrichment_fdr10"]
        if enr:
            lines.append(f"\n**Significant Functional Enrichments (K={K_show}, FDR < 0.10):**")
            lines.append("| Cluster | Ontology | Term | In Cluster / Total | Odds | p-val | q-FDR |")
            lines.append("|---|---|---|---:|---:|---:|---:|")
            for e in enr:
                lines.append(f"| C{e['cluster']} | {e['ontology']} | {e['term']} | {e['in_cluster']}/{e['total_term']} | {e['odds']} | {e['p']:.2e} | {e['q_fdr']:.4f} |")

    lines.append("\n## 3. Cluster Split Contingency: K = 4 (rows) → K = 5 (cols)")
    lines.append("| K=4 \\ K=5 | C0 | C1 | C2 | C3 | C4 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for i, row in enumerate(cont_4_5):
        lines.append(f"| **K4-C{i}** | " + " | ".join(str(x) for x in row) + " |")

    lines.append("\n## 4. Cluster Split Contingency: K = 5 (rows) → K = 6 (cols)")
    lines.append("| K=5 \\ K=6 | C0 | C1 | C2 | C3 | C4 | C5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for i, row in enumerate(cont_5_6):
        lines.append(f"| **K5-C{i}** | " + " | ".join(str(x) for x in row) + " |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved K-taxonomy comparison -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
