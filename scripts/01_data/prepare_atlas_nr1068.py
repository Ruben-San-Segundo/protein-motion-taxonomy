"""Incremental downloader/cacher for all 1,068 non-redundant ATLAS proteins (R1, R2, R3 compact CA videos).

Stores only compact float16 CA trajectories (101 frames = 1 ns stride per replicate -> ~120 KB/protein for all 3 reps,
~130 MB total on disk) + exact 1,001-frame RMSF for R1, R2, R3. Deletes temporary zips immediately.
Resumable: skips proteins whose .npz already exists.
"""
import csv
import io
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mdtraj as md
import numpy as np
import requests

STUDY_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3] / "caid_baseline"
INFO_TSV = ROOT / "data" / "atlas" / "ATLAS_parsable_latest" / "2023_03_09_ATLAS_info.tsv"
CACHE_DIR = ROOT / "data" / "atlas" / "nr1068_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_JSON = CACHE_DIR / "manifest_nr1068.json"

FRAME_STRIDE = 10  # 1001 frames -> 101 frames (1.0 ns/frame over 100 ns) for all 3 replicates


def extract_one_rep(pdb_path: Path, xtc_path: Path) -> tuple[np.ndarray, np.ndarray]:
    t = md.load(str(xtc_path), top=str(pdb_path))
    ca_idx = t.topology.select("name CA")
    t_ca = t.atom_slice(ca_idx)
    t_ca.superpose(t_ca, 0)
    xyz_full = (t_ca.xyz * 10.0).astype(np.float32)  # (T, L, 3) in Angstrom
    diff = xyz_full - xyz_full.mean(axis=0, keepdims=True)
    rmsf = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=0)).astype(np.float32)
    return xyz_full[::FRAME_STRIDE].astype(np.float16), rmsf


def process_protein(pid: str) -> dict:
    npz_path = CACHE_DIR / f"{pid}.npz"
    if npz_path.exists():
        return {"pid": pid, "status": "cached"}

    local_dir = ROOT / "data" / "atlas" / pid
    try:
        if (local_dir / f"{pid}.pdb").exists() and (local_dir / f"{pid}_R3.xtc").exists():
            pdb_p = local_dir / f"{pid}.pdb"
            xyz_r1, rmsf_r1 = extract_one_rep(pdb_p, local_dir / f"{pid}_R1.xtc")
            xyz_r2, rmsf_r2 = extract_one_rep(pdb_p, local_dir / f"{pid}_R2.xtc")
            xyz_r3, rmsf_r3 = extract_one_rep(pdb_p, local_dir / f"{pid}_R3.xtc")
        else:
            url = f"https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/{pid}"
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            with tempfile.TemporaryDirectory() as tmpd:
                tmp = Path(tmpd)
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    for fname in [f"{pid}.pdb", f"{pid}_R1.xtc", f"{pid}_R2.xtc", f"{pid}_R3.xtc"]:
                        z.extract(fname, tmp)
                pdb_p = tmp / f"{pid}.pdb"
                xyz_r1, rmsf_r1 = extract_one_rep(pdb_p, tmp / f"{pid}_R1.xtc")
                xyz_r2, rmsf_r2 = extract_one_rep(pdb_p, tmp / f"{pid}_R2.xtc")
                xyz_r3, rmsf_r3 = extract_one_rep(pdb_p, tmp / f"{pid}_R3.xtc")

        np.savez_compressed(
            npz_path,
            xyz_r1=xyz_r1, rmsf_r1=rmsf_r1,
            xyz_r2=xyz_r2, rmsf_r2=rmsf_r2,
            xyz_r3=xyz_r3, rmsf_r3=rmsf_r3,
        )
        return {"pid": pid, "status": "ok", "L": int(xyz_r1.shape[1])}
    except Exception as exc:
        return {"pid": pid, "status": f"err: {exc}"}


def main():
    with open(INFO_TSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["non_redundant_protein"] == "True"]

    manifest = []
    for r in rows:
        manifest.append({
            "pid": r["PDB"],
            "uniprot": r["UniProt"].strip(),
            "length": int(r["length"]),
            "cath": r["CATH_class"].split(", ")[0].strip('"'),
            "ecod": r["ECOD_architecture"].split(", ")[0].strip('"'),
            "scop": r["SCOP_class"].split(", ")[0].strip('"'),
            "n_domains": r["SWORD_ID"].count("Dom. n°"),
            "sword_multi": 1 if r["SWORD_ID"].count("Dom. n°") >= 2 else 0,
            "avg_rmsf": float(r["avg_RMSF"]) if r["avg_RMSF"] not in ("", "-") else 0.0,
            "sequence": r["sequence"],
            "name": r["protein_name"],
        })
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pids = [m["pid"] for m in manifest]
    already = sum(1 for p in pids if (CACHE_DIR / f"{p}.npz").exists())
    print(f"ATLAS NR1068 manifest saved ({len(pids)} proteins; already cached={already}) -> {MANIFEST_JSON}", flush=True)

    done = 0
    errs = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_protein, pid) for pid in pids]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if str(res["status"]).startswith("err"):
                errs += 1
                print(f"  [{done:4d}/{len(pids)}] FAIL {res['pid']}: {res['status']}", flush=True)
            elif done % 25 == 0 or done == len(pids):
                print(f"  [{done:4d}/{len(pids)}] OK (last={res['pid']} {res['status']}, errs={errs})", flush=True)
    print(f"Finished NR1068 cache: {done - errs}/{len(pids)} OK, {errs} errors.", flush=True)


if __name__ == "__main__":
    main()
