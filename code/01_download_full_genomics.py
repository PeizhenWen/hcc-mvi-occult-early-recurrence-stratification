#!/usr/bin/env python3
"""Stage 1a - Expanded real somatic genomics download for Article 14 (H03).

For each of the six cBioPortal HCC cohorts this script pulls (public REST API, no login):
  * the full molecular-profile and sample-list catalogue,
  * MUTATION_EXTENDED calls for an expanded routine-panel driver gene set (incl. TERT promoter rows),
  * discrete copy-number calls (GISTIC-style -2..2) for routine-panel amplicons/deletions where available,
  * per-sample gene-panel assignments (MSK-IMPACT 341/410/468/505) and panel gene content,
  * the "sequenced" sample list (denominator for wild-type calls).
It also archives the CHCC-HBV (Gao et al., Cell 2019) public supplementary tables downloaded from the
Elsevier CDN (HTTP 200) and records SHA-256 for every raw file in DATA_MANIFEST.json / SHA256SUMS.txt.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
GEN = RAW / "genomics"
GEN.mkdir(parents=True, exist_ok=True)

STUDIES = ["hcc_clca_2024", "lihc_amc_prv", "lihc_tcga_pan_can_atlas_2018",
           "hcc_inserm_fr_2015", "hcc_meric_2021", "hcc_msk_2024"]
GENES = {7157: "TP53", 1499: "CTNNB1", 8312: "AXIN1", 8289: "ARID1A", 196528: "ARID2", 5925: "RB1",
         9817: "KEAP1", 4780: "NFE2L2", 213: "ALB", 338: "APOB", 7248: "TSC1", 7249: "TSC2",
         5290: "PIK3CA", 1029: "CDKN2A", 5728: "PTEN", 8314: "BAP1", 7015: "TERT"}
CNA_GENES = {595: "CCND1", 9965: "FGF19", 4609: "MYC", 1029: "CDKN2A", 7422: "VEGFA", 4233: "MET"}
API = "https://www.cbioportal.org/api"


def fetch(url: str, body: dict | list | None = None) -> object:
    data = json.dumps(body).encode() if body is not None else None
    hdr = {"User-Agent": "Mozilla/5.0 (H03-academic)", "Accept": "application/json"}
    if data is not None:
        hdr["Content-Type"] = "application/json"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=hdr)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def main() -> None:
    log = {}
    for st in STUDIES:
        profs = fetch(f"{API}/studies/{st}/molecular-profiles")
        lists = fetch(f"{API}/studies/{st}/sample-lists")
        (GEN / f"{st}_molecular_profiles.json").write_text(json.dumps(profs, indent=1))
        (GEN / f"{st}_sample_lists.json").write_text(json.dumps(lists, indent=1))
        list_ids = [s["sampleListId"] for s in lists]
        seq_list = next((x for x in (f"{st}_sequenced", f"{st}_cnaseq", f"{st}_all") if x in list_ids), f"{st}_all")
        seq = fetch(f"{API}/sample-lists/{seq_list}/sample-ids")
        pd.DataFrame({"sampleId": seq}).to_csv(GEN / f"{st}_sequenced_samples.tsv", sep="\t", index=False)
        entry = {"sequenced_list": seq_list, "n_sequenced": len(seq)}

        mut_prof = next((p["molecularProfileId"] for p in profs if p["molecularAlterationType"] == "MUTATION_EXTENDED"), None)
        if mut_prof:
            muts = fetch(f"{API}/molecular-profiles/{mut_prof}/mutations/fetch?projection=DETAILED",
                         {"sampleListId": f"{st}_all", "entrezGeneIds": list(GENES)})
            rows = [{"patientId": m.get("patientId"), "sampleId": m.get("sampleId"),
                     "gene": GENES.get(m.get("entrezGeneId"), str(m.get("entrezGeneId"))),
                     "mutationType": m.get("mutationType"), "proteinChange": m.get("proteinChange"),
                     "chr": m.get("chr"), "startPosition": m.get("startPosition"),
                     "variantType": m.get("variantType"),
                     "tumorAltCount": m.get("tumorAltCount"), "tumorRefCount": m.get("tumorRefCount")} for m in muts]
            pd.DataFrame(rows).to_csv(GEN / f"{st}_expanded_mutations.tsv", sep="\t", index=False)
            entry["mutation_profile"] = mut_prof
            entry["mutation_rows"] = len(rows)

        cna_prof = next((p["molecularProfileId"] for p in profs
                         if p["molecularAlterationType"] == "COPY_NUMBER_ALTERATION" and p.get("datatype") == "DISCRETE"), None)
        if cna_prof:
            cl = f"{st}_cna" if f"{st}_cna" in list_ids else f"{st}_all"
            cna = fetch(f"{API}/molecular-profiles/{cna_prof}/discrete-copy-number/fetch?discreteCopyNumberEventType=ALL&projection=SUMMARY",
                        {"sampleListId": cl, "entrezGeneIds": list(CNA_GENES)})
            rows = [{"patientId": c.get("patientId"), "sampleId": c.get("sampleId"),
                     "gene": CNA_GENES.get(c.get("entrezGeneId")), "alteration": c.get("alteration")} for c in cna]
            pd.DataFrame(rows).to_csv(GEN / f"{st}_discrete_cna.tsv", sep="\t", index=False)
            cna_samples = fetch(f"{API}/sample-lists/{cl}/sample-ids")
            pd.DataFrame({"sampleId": cna_samples}).to_csv(GEN / f"{st}_cna_samples.tsv", sep="\t", index=False)
            entry["cna_profile"] = cna_prof
            entry["cna_rows"] = len(rows)
            entry["n_cna_samples"] = len(cna_samples)

        # Gene panel assignment (targeted panels only)
        try:
            gp = fetch(f"{API}/gene-panel-data/fetch",
                       {"sampleMolecularIdentifiers": [{"molecularProfileId": mut_prof, "sampleId": s} for s in seq]})
            pd.DataFrame([{"sampleId": g["sampleId"], "genePanelId": g.get("genePanelId"), "profiled": g.get("profiled")}
                          for g in gp]).to_csv(GEN / f"{st}_gene_panel_assignment.tsv", sep="\t", index=False)
            entry["panels"] = sorted({str(g.get("genePanelId")) for g in gp})
        except Exception as exc:  # noqa: BLE001
            entry["panels"] = f"unavailable: {exc}"
        log[st] = entry
        print(st, entry, flush=True)

    panel_genes = {}
    for pid in ["IMPACT341", "IMPACT410", "IMPACT468", "IMPACT505"]:
        gp = fetch(f"{API}/gene-panels/{pid}")
        panel_genes[pid] = sorted(g["hugoGeneSymbol"] for g in gp.get("genes", []))
    (GEN / "msk_impact_panel_genes.json").write_text(json.dumps(panel_genes, indent=1))
    (GEN / "download_log.json").write_text(json.dumps(log, indent=1))

    # Rebuild manifest + SHA256 for every raw file on disk
    files = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt") and not p.name.startswith("."):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            files.append({"relative_path": str(p.relative_to(RAW)), "bytes": p.stat().st_size, "sha256": h})
    (RAW / "DATA_MANIFEST.json").write_text(json.dumps({"topic_id": "H03", "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                      "n_files": len(files), "files": files}, indent=1))
    (RAW / "SHA256SUMS.txt").write_text("".join(f"{f['sha256']}  {f['relative_path']}\n" for f in files))
    print("manifest files:", len(files))


if __name__ == "__main__":
    main()
