"""Fetch UniProt GO (MF/BP/CC) and EC enzyme annotations for all 1,068 non-redundant ATLAS proteins."""
import csv
import json
import time
from collections import Counter
from pathlib import Path

import requests

STUDY_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3] / "caid_baseline"
INFO_TSV = ROOT / "data" / "atlas" / "ATLAS_parsable_latest" / "2023_03_09_ATLAS_info.tsv"
OUT_JSON = ROOT / "data" / "atlas" / "atlas_nr_uniprot_go_ec.json"

EC_TOP_NAMES = {
    "1": "EC1_Oxidoreductases",
    "2": "EC2_Transferases",
    "3": "EC3_Hydrolases",
    "4": "EC4_Lyases",
    "5": "EC5_Isomerases",
    "6": "EC6_Ligases",
    "7": "EC7_Translocases",
}


def fetch_batch(accessions: list[str]) -> dict[str, dict]:
    url = "https://rest.uniprot.org/uniprotkb/accessions"
    params = {
        "accessions": ",".join(accessions),
        "fields": "accession,protein_name,ec,go_f,go_p,go_c,cc_catalytic_activity,ft_binding,ft_act_site",
        "format": "json",
        "size": str(len(accessions)),
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    out = {}
    for entry in r.json().get("results", []):
        acc = entry.get("primaryAccession", "")
        # Parse EC numbers
        ecs = []
        pdesc = entry.get("proteinDescription", {})
        rec = pdesc.get("recommendedName", {})
        for ec_obj in rec.get("ecNumbers", []):
            if ec_obj.get("value"):
                ecs.append(ec_obj["value"])
        for sub in pdesc.get("submissionNames", []):
            for ec_obj in sub.get("ecNumbers", []):
                if ec_obj.get("value") and ec_obj["value"] not in ecs:
                    ecs.append(ec_obj["value"])

        # Parse GO terms by aspect (F=Molecular Function, P=Biological Process, C=Cellular Component)
        go_f, go_p, go_c = [], [], []
        for xref in entry.get("uniProtKBCrossReferences", []):
            if xref.get("database") != "GO":
                continue
            gid = xref.get("id", "")
            term = ""
            for prop in xref.get("properties", []):
                if prop.get("key") == "GoTerm":
                    term = prop.get("value", "")
                    break
            if term.startswith("F:"):
                go_f.append({"id": gid, "term": term[2:]})
            elif term.startswith("P:"):
                go_p.append({"id": gid, "term": term[2:]})
            elif term.startswith("C:"):
                go_c.append({"id": gid, "term": term[2:]})

        ec_top = EC_TOP_NAMES.get(ecs[0].split(".")[0], "Non-Enzyme") if ecs else "Non-Enzyme"
        out[acc] = {
            "ec": ecs,
            "ec_top": ec_top,
            "is_enzyme": len(ecs) > 0,
            "go_f": go_f,
            "go_p": go_p,
            "go_c": go_c,
        }
    return out


def main():
    with open(INFO_TSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    nr_rows = [r for r in rows if r["non_redundant_protein"] == "True"]
    accs = sorted({r["UniProt"].strip() for r in nr_rows if r["UniProt"].strip() not in ("", "-")})
    print(f"NR ATLAS proteins: {len(nr_rows)} | Unique valid UniProt IDs: {len(accs)}")

    acc_map = {}
    bs = 100
    for i in range(0, len(accs), bs):
        batch = accs[i:i + bs]
        try:
            res = fetch_batch(batch)
            acc_map.update(res)
        except Exception as exc:
            print(f"  Batch {i} failed ({exc}), retrying...")
            time.sleep(2)
            res = fetch_batch(batch)
            acc_map.update(res)
        print(f"  Fetched {min(i + bs, len(accs))}/{len(accs)} UniProt entries (mapped={len(acc_map)})")

    # Map back to PDB_chain IDs
    pdb_map = {}
    ec_counter = Counter()
    gof_counter = Counter()
    has_go = 0
    for r in nr_rows:
        pid = r["PDB"]
        u = r["UniProt"].strip()
        info = acc_map.get(u, {"ec": [], "ec_top": "Unknown", "is_enzyme": False, "go_f": [], "go_p": [], "go_c": []})
        pdb_map[pid] = {"uniprot": u, **info}
        ec_counter[info["ec_top"]] += 1
        if info["go_f"] or info["go_p"] or info["go_c"]:
            has_go += 1
        for g in info["go_f"]:
            gof_counter[g["term"]] += 1

    OUT_JSON.write_text(json.dumps(pdb_map, indent=2), encoding="utf-8")
    print(f"\nSaved {len(pdb_map)} ATLAS NR functional annotations -> {OUT_JSON}")
    print(f"Proteins with GO annotations: {has_go}/{len(nr_rows)} ({100*has_go/len(nr_rows):.1f}%)")
    print("EC Top-level class distribution:")
    for k, v in ec_counter.most_common():
        print(f"  {v:4d} ({100*v/len(nr_rows):5.1f}%)  {k}")
    print("\nTop 15 GO Molecular Function terms:")
    for k, v in gof_counter.most_common(15):
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
