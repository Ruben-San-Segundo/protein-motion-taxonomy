"""Study 1 — Benchmark of Tabular Classifiers (LogReg vs. SVM-RBF vs. Random Forest vs. MLP)
vs. 2D MultiResMatrixCNN across all 1,068 NR ATLAS proteins (10-fold Stratified CV).

Uses cached features (feat_stat_dyn_r1_nr1068.npz, esm2_150m_nr1068.npy, sig16_r123_nr1068.npz).
"""
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
RES_DIR = STUDY_DIR / "results"
CACHE_DIR = SCRIPT_DIR.parents[2] / "caid_baseline" / "data" / "atlas" / "nr1068_cache"
GO_EC_JSON = SCRIPT_DIR.parents[2] / "caid_baseline" / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"

OUT_JSON = RES_DIR / "study1_tabular_classifiers_1068.json"
OUT_MD = RES_DIR / "STUDY1_TABULAR_CLASSIFIERS_REPORT.md"


def make_classifiers():
    return {
        "LogReg": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1500, C=0.25, class_weight="balanced")),
        ]),
        "SVM-RBF": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.5, class_weight="balanced", probability=True, random_state=42)),
        ]),
        "RF": lambda: RandomForestClassifier(
            n_estimators=300, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "MLP": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=300,
                early_stopping=True, n_iter_no_change=15, random_state=42,
            )),
        ]),
    }


def eval_10fold(X: np.ndarray, y: np.ndarray, clf_fn, is_binary: bool) -> float:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    n_cls = len(np.unique(y))
    probs = np.zeros((len(y), n_cls), dtype=np.float64)
    for tr, te in skf.split(X, y):
        clf = clf_fn()
        clf.fit(X[tr], y[tr])
        probs[te] = clf.predict_proba(X[te])
    if is_binary:
        return round(float(roc_auc_score(y, probs[:, 1])), 4)
    return round(float(f1_score(y, np.argmax(probs, axis=1), average="macro")), 4)


def main():
    manifest = json.loads((CACHE_DIR / "manifest_nr1068.json").read_text(encoding="utf-8"))
    go_ec = json.loads(GO_EC_JSON.read_text(encoding="utf-8"))
    items = [{**it, **go_ec.get(it["pid"], {})} for it in manifest]
    N = len(items)

    feats = np.load(CACHE_DIR / "feat_stat_dyn_r1_nr1068.npz")
    X_stat, X_dyn = feats["X_stat"], feats["X_dyn"]
    X_esm = np.load(CACHE_DIR / "esm2_150m_nr1068.npy")
    X_all = np.concatenate([X_dyn, X_stat, X_esm], axis=1)

    sig = np.load(CACHE_DIR / "sig16_r123_nr1068.npz", allow_pickle=True)
    S_mean = (sig["S1"] + sig["S2"] + sig["S3"]) / 3.0
    km = KMeans(n_clusters=5, n_init=50, random_state=42).fit(StandardScaler().fit_transform(S_mean))
    rmsf = np.expm1(S_mean[:, 0])
    order = np.argsort([float(np.mean(rmsf[km.labels_ == c])) for c in range(5)])
    remap = {int(o): int(n) for n, o in enumerate(order)}
    y_k5 = np.array([remap[int(c)] for c in km.labels_])

    cath_main = ["Alpha Beta", "Mainly Alpha", "Mainly Beta"]
    idx_cath = [i for i, it in enumerate(items) if it["cath"] in cath_main]
    ecod_top8 = [k for k, v in Counter(it["ecod"] for it in items).most_common(8) if v >= 30]
    idx_ecod = [i for i, it in enumerate(items) if it["ecod"] in ecod_top8]
    idx_enz = [i for i, it in enumerate(items) if it.get("ec_top") not in (None, "Unknown")]

    tasks = [
        ("SWORD_binary", list(range(N)), np.array([it["sword_multi"] for it in items]), True, False),
        ("CATH_3class", idx_cath, np.array([cath_main.index(items[i]["cath"]) for i in idx_cath]), False, False),
        ("ECOD_top8", idx_ecod, np.array([ecod_top8.index(items[i]["ecod"]) for i in idx_ecod]), False, False),
        ("Enzyme_binary", idx_enz, np.array([1 if items[i]["is_enzyme"] else 0 for i in idx_enz]), True, False),
        ("GO_ATP_binding", list(range(N)), np.array([1 if any(g["term"] == "ATP binding" for g in it.get("go_f", [])) else 0 for it in items]), True, False),
        ("GO_DNA_binding", list(range(N)), np.array([1 if any(g["term"] == "DNA binding" for g in it.get("go_f", [])) else 0 for it in items]), True, False),
        ("Motion_K5_300ns", list(range(N)), y_k5, False, True),
    ]

    views = {
        "Seq (ESM-2)": X_esm,
        "Static (D_bar)": X_stat,
        "Pure Dyn": X_dyn,
        "All Fusion": X_all,
    }
    clfs = make_classifiers()

    results = {}
    for tname, idxs, y, is_bin, skip_dyn in tasks:
        print(f"\n=== {tname} (N={len(idxs)}) ===", flush=True)
        results[tname] = {}
        for vname, Xv in views.items():
            if skip_dyn and vname in ("Pure Dyn", "All Fusion"):
                continue
            results[tname][vname] = {}
            row_str = f"  {vname:15s} |"
            for cname, cfn in clfs.items():
                sc = eval_10fold(Xv[idxs], y, cfn, is_bin)
                results[tname][vname][cname] = sc
                row_str += f" {cname}={sc:.3f}"
            print(row_str, flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compare against best 2D CNN
    cnn_data = json.loads((RES_DIR / "study1_cnn_res_aug_1068_results.json").read_text(encoding="utf-8"))["resolution_ablation"]

    lines = [
        "# Study 1 — Tabular Classifiers (LogReg vs. SVM-RBF vs. RF vs. MLP) vs. 2D CNN (10-Fold CV)",
        "",
        "| Task | View | LogReg | SVM-RBF | RF | MLP | Best Tabular | Best 2D CNN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tname, vdict in results.items():
        for vname, cdict in vdict.items():
            best_t = max(cdict.items(), key=lambda kv: kv[1])
            cnn_str = "—"
            if tname in cnn_data and vname in ("Pure Dyn", "All Fusion"):
                ckey = "CNN_Pure_Dynamics" if vname == "Pure Dyn" else "CNN_Full_Video"
                best_c = max(cnn_data[tname][ckey][str(r)]["AllAug_TTA"]["score"] for r in [32, 64, 128, 256])
                cnn_str = f"**{best_c:.3f}**"
            lines.append(
                f"| {tname} | {vname} | {cdict['LogReg']:.3f} | {cdict['SVM-RBF']:.3f} | "
                f"{cdict['RF']:.3f} | {cdict['MLP']:.3f} | {best_t[1]:.3f} ({best_t[0]}) | {cnn_str} |"
            )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
