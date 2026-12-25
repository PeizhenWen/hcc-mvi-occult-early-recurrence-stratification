#!/usr/bin/env python3
"""Stage 1b - Patient-level harmonisation of seven public HCC cohorts (Article 14, H03).

Output: _WORK/03_results/analysis_dataset.csv (one row per patient, all 7 cohorts) and
        _WORK/03_results/cohort_flow.json (exclusions and denominators).
Every variable is derived deterministically from files in _WORK/01_raw_data/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
GEN = RAW / "genomics"
RES = ROOT / "_WORK/03_results"
RES.mkdir(parents=True, exist_ok=True)

CORE = ["TP53", "CTNNB1", "AXIN1", "ARID1A", "ARID2", "RB1", "KEAP1", "NFE2L2",
        "TSC1", "TSC2", "PIK3CA", "CDKN2A", "PTEN", "BAP1"]          # harmonised coding-exon set (all platforms)
EXTENDED = ["ALB", "APOB"]                                           # MSK-IMPACT 505 includes ALB. No MSK panel includes APOB.
PROLIF = ["TP53", "RB1", "AXIN1", "ARID1A"]                          # pre-specified proliferative-aggressive archetype
FUNCTIONAL = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del",
              "In_Frame_Ins", "Splice_Site", "Nonstop_Mutation", "Translation_Start_Site"}
ER_MONTHS = 24.0


def rd(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, na_values=[""])


def num(s):
    return pd.to_numeric(s, errors="coerce")


def gene_matrix(mut: pd.DataFrame, patients: list[str]) -> pd.DataFrame:
    """Binary patient x gene matrix from functional coding mutations + TERT promoter flag."""
    m = mut.copy()
    m["startPosition"] = num(m.get("startPosition"))
    coding = m[m["mutationType"].isin(FUNCTIONAL)]
    out = pd.DataFrame(0, index=patients, columns=CORE + EXTENDED + ["TERTp"])
    for g in CORE + EXTENDED:
        ids = set(coding.loc[coding["gene"] == g, "patientId"]) & set(patients)
        out.loc[list(ids), g] = 1
    tp = m[(m["gene"] == "TERT") & (m["mutationType"] == "5'Flank") & m["startPosition"].between(1295000, 1295400)]
    out.loc[list(set(tp["patientId"]) & set(patients)), "TERTp"] = 1
    return out


def archetype(gm: pd.DataFrame) -> pd.Series:
    prolif = gm[PROLIF].max(axis=1) == 1
    ctn = (gm["CTNNB1"] == 1) & ~prolif
    return pd.Series(np.where(prolif, "Proliferative", np.where(ctn, "CTNNB1", "Other")), index=gm.index)


def er24_from_time(time_m: pd.Series, event: pd.Series) -> pd.Series:
    """1 = event <=24 m; 0 = event-free follow-up >=24 m or event after 24 m; NaN = censored <24 m."""
    out = pd.Series(np.nan, index=time_m.index)
    out[(event == 1) & (time_m <= ER_MONTHS)] = 1
    out[(time_m > ER_MONTHS)] = 0
    out[(event == 0) & (time_m >= ER_MONTHS)] = 0
    return out


def tumor_size_cm(s: pd.Series) -> pd.Series:
    def f(x):
        if pd.isna(x):
            return np.nan
        try:
            return max(float(v) for v in str(x).replace("x", "*").replace("X", "*").split("*") if v.strip())
        except ValueError:
            return np.nan
    return s.map(f)


def main() -> None:
    flow: dict = {}
    frames = []

    # ------------------------------------------------------------------ CLCA (Track A, binary early recurrence)
    t1 = pd.read_excel(RAW / "primary/clca_nature2024_MOESM3_ESM.xlsx", sheet_name="Table 1a", header=2, dtype=str)
    c = t1.columns
    cl = pd.DataFrame({"patient": t1[c[0]].str.strip()})
    cl["age"] = num(t1[c[2]]); cl["male"] = num(t1[c[1]])
    cl["hbv"] = num(t1[c[15]]); cl["hcv"] = num(t1[c[16]])
    cl["cirrhosis"] = (t1[c[17]].str.strip() == "Cirrhosis").astype(float)
    cl["mvi_grade"] = t1[c[19]].str.strip()
    cl["vi"] = cl["mvi_grade"].map({"M0": 0, "M1": 1, "M2": 1})
    afp_raw = t1[c[20]].astype(str).str.replace("＞", ">").str.strip()
    cl["afp_above_limit"] = afp_raw.str.startswith(">").astype(int)
    cl["afp"] = num(afp_raw.str.lstrip(">"))
    cl["multifocal"] = num(t1[c[26]])
    cl["size_cm"] = tumor_size_cm(t1[c[27]])
    bclc = t1[c[28]].astype(str).str.strip()
    cl["bclc"] = bclc.replace({"0.0": "0"})
    cl["stage3"] = cl["bclc"].map({"0": 0, "A": 0, "B": 1, "C": 2})
    op = pd.to_datetime(t1[c[29]].str.strip(), format="%Y.%m.%d", errors="coerce")
    rec = num(t1[c[30]]); rfs_d = num(t1[c[34]])
    cl["grade_high"] = t1[c[18]].str.strip().isin(["Level III", "Level IV"]).astype(float)
    cl.loc[t1[c[18]].isna(), "grade_high"] = np.nan
    cl["rec_status"] = rec
    cl["rfs_m"] = rfs_d / 30.4375
    # Censoring-integrity quarantine:
    # All 217 CLCA disease-free cases lack individual censoring/follow-up dates (RFS days = '/').
    # NEVER code un-dated disease-free patients as confirmed 24-month negatives in `er24`!
    # Only patients with direct observed timing evidence enter verified `er24`:
    #   er24 = 1 if recurred <= 730 days (n=144); er24 = 0 if recurred > 730 days (n=25, proven recurrence-free at 24m).
    # Administrative calendar bounds are quarantined in `er24_admin_*` strictly for supplementary fragility auditing.
    last_event = pd.Timestamp("2021-09-30")       # latest recurrence/death month recorded in Table 1a
    pess_cut = pd.Timestamp("2020-12-31")         # pessimistic alternative administrative cut-off
    fu_primary = (last_event - op).dt.days / 30.4375
    fu_pess = (pess_cut - op).dt.days / 30.4375
    cl["admin_fu_m"] = fu_primary
    cl["missing_censor_date"] = ((rec == 0) & rfs_d.isna()).astype(int)
    er_verified = pd.Series(np.nan, index=cl.index)
    er_verified[(rec == 1) & (rfs_d <= 730)] = 1.0
    er_verified[(rec == 1) & (rfs_d > 730)] = 0.0
    cl["er24"] = er_verified
    er_admin = er_verified.copy()
    er_admin[(rec == 0) & (fu_primary >= ER_MONTHS)] = 0.0
    cl["er24_admin_primary"] = er_admin
    er_p = er_admin.copy()
    er_p[(rec == 0) & (fu_pess < ER_MONTHS)] = np.nan
    cl["er24_admin_pess"] = er_p
    er_o = er_verified.copy()
    er_o[(rec == 0)] = 0.0
    cl["er24_admin_optim"] = er_o
    cl["vi_definition"] = "histologic_M0_M2"
    cl["admin_non_event"] = ((rec == 0) & (er_admin == 0)).astype(float)
    smp = rd(RAW / "primary/hcc_clca_2024_clinical_sample.tsv").set_index("patientId")
    for col, src in [("chromothripsis", "NUMBER_OF_CHROMOTHRPSIS"), ("ecdna", "NUMBER_OF_EXTRACHROMOSOMAL_DNA"),
                     ("chromoplexy", "NUMBER_OF_CHOROMOPLEXY"), ("kataegis", "NUMBER_OF_KATAEGIS"),
                     ("tmb", "TMB_NONSYNONYMOUS"), ("ploidy", "TUMOR_PLOIDY"), ("purity", "TUMOR_PURITY")]:
        cl[col] = num(cl["patient"].map(smp[src]))
    mut = rd(GEN / "hcc_clca_2024_expanded_mutations.tsv")
    gm = gene_matrix(mut, cl["patient"].tolist())
    cl = cl.join(gm, on="patient"); cl["sequenced"] = 1
    cl["cohort"] = "CLCA"; cl["track"] = "A_CrossSectional_MVI"; cl["region"] = "East Asia"; cl["platform"] = "WGS"
    cl["tert_covered"] = 1
    flow["CLCA"] = {"n": len(cl), "mvi_known": int(cl["vi"].notna().sum()), "m0": int((cl["mvi_grade"] == "M0").sum()),
                    "m1": int((cl["mvi_grade"] == "M1").sum()), "m2": int((cl["mvi_grade"] == "M2").sum()),
                    "rec_status_known": int(rec.notna().sum()), "recurred": int((rec == 1).sum()),
                    "disease_free_no_censor_date": int(((rec == 0) & rfs_d.isna()).sum()),
                    "recurred_le24": int(((rec == 1) & (rfs_d <= 730)).sum()), "recurred_gt24": int(((rec == 1) & (rfs_d > 730)).sum()),
                    "er24_verified_timing_only": int(er_verified.notna().sum()),
                    "er24_admin_primary_audit_only": int(er_admin.notna().sum()), "er24_events_primary": int((er_verified == 1).sum()),
                    "er24_determinable_pessimistic": int(er_p.notna().sum()), "er24_determinable_optimistic": int(er_o.notna().sum()),
                    "op_date_min": str(op.min().date()), "op_date_max": str(op.max().date()),
                    "disease_free_min_admin_fu_m": float(round(fu_primary[rec == 0].min(), 1)),
                    "disease_free_n_admin_fu_ge24_pess": int(((rec == 0) & (fu_pess >= 24)).sum()),
                    "admin_non_events_primary": int(((rec == 0) & (er_admin == 0)).sum()),
                    "hbv_negative": int((cl["hbv"] == 0).sum())}
    frames.append(cl)

    # ------------------------------------------------------------------ CHCC-HBV (Track A, continuous RFS)
    ch = pd.read_csv(RAW / "validation/chcc_hbv_cell2019_tableS1_clinical_molecular.tsv", sep="\t")
    cc = ch.columns
    hb = pd.DataFrame({"patient": ch[cc[0]].astype(str)})
    hb["age"] = num(ch["Age"]); hb["male"] = (ch["Gender"] == "male").astype(float)
    hb["hbv"] = 1.0; hb["hcv"] = 0.0
    hb["cirrhosis"] = num(ch["Liver cirrhosis (1, yes; 0, no)"])
    hb["vi"] = num(ch["Tumor thrombus (1, yes; 0, no)"])
    # Tumor thrombus is not histologic MVI grade M0/M1/M2. Keep it out of the M0 label.
    hb["mvi_grade"] = pd.Series(pd.NA, index=hb.index, dtype="object")
    hb.loc[hb["vi"] == 1, "mvi_grade"] = "Thrombus-positive"
    hb.loc[hb["vi"] == 0, "mvi_grade"] = "Thrombus-negative"
    hb["vi_definition"] = "tumor_thrombus"
    hb["afp"] = num(ch[[x for x in cc if "AFP" in x][0]])
    hb["multifocal"] = (num(ch["Tumor number"]) > 1).astype(float)
    hb["size_cm"] = num(ch["Tumor size (cm)"])
    hb["bclc"] = ch["BCLC stage"].astype(str).str.strip()
    hb["stage3"] = hb["bclc"].map({"0": 0, "A": 0, "B": 1, "C": 2})
    hb["rfs_m"] = num(ch["Recurrence-free survival (month)"]); hb["rec_status"] = num(ch["Recurrence  (1, yes; 0, no)"])
    hb["os_m"] = num(ch["Overall survial (month)"]); hb["os_status"] = num(ch["Survial  (1, dead; 0, alive)"])
    hb["er24"] = er24_from_time(hb["rfs_m"], hb["rec_status"])
    snv = pd.read_csv(RAW / "validation/chcc_hbv_cell2019_tableS1_snv_indel.tsv", sep="\t", dtype=str)
    keep = snv["Exonic Function in refGene"].fillna("").str.contains("nonsynonymous|stopgain|stoploss|frameshift|nonframeshift") | \
        snv["Function in refGene"].fillna("").str.contains("splicing")
    s2 = snv[keep]
    gmh = pd.DataFrame(0, index=hb["patient"], columns=CORE + EXTENDED + ["TERTp"])
    for g in CORE + EXTENDED:
        ids = set(s2.loc[s2["Gene symbol"] == g, "Sample ID"]) & set(hb["patient"])
        gmh.loc[list(ids), g] = 1
    hb = hb.join(gmh, on="patient"); hb["sequenced"] = 1
    hb["cohort"] = "CHCC-HBV"; hb["track"] = "A"; hb["region"] = "East Asia"; hb["platform"] = "WES"; hb["tert_covered"] = 0
    # cross-check against the published per-gene mutation flags (Table S1 sheet 1)
    xchk = {g: int(((ch[f"{g} mutation"].notna()).astype(int).values == hb[g].values).mean() * 1000) / 10
            for g in ["TP53", "CTNNB1", "AXIN1", "ARID1A", "RB1", "KEAP1", "TSC2", "ALB", "APOB"]}
    flow["CHCC-HBV"] = {"n": len(hb), "recurred": int((hb["rec_status"] == 1).sum()), "deaths": int((hb["os_status"] == 1).sum()),
                        "er24_determinable": int(hb["er24"].notna().sum()), "er24_events": int((hb["er24"] == 1).sum()),
                        "vi_pos": int((hb["vi"] == 1).sum()), "flag_concordance_pct": xchk,
                        "pdc_cases": 171}
    frames.append(hb)

    # ------------------------------------------------------------------ TCGA-LIHC (Track A, continuous DFS)
    pc = rd(RAW / "validation/lihc_tcga_pan_can_atlas_2018_clinical_patient.tsv")
    ps = rd(RAW / "validation/lihc_tcga_pan_can_atlas_2018_clinical_sample.tsv")
    lg = rd(RAW / "validation/lihc_tcga_clinical_patient.tsv").set_index("patientId")
    tc = pd.DataFrame({"patient": pc["patientId"]})
    onc = ps.drop_duplicates("patientId").set_index("patientId")["ONCOTREE_CODE"]
    tc["oncotree"] = tc["patient"].map(onc)
    tc["age"] = num(pc["AGE"]); tc["male"] = (pc["SEX"] == "Male").astype(float)
    rf = tc["patient"].map(lg["HISTORY_HEPATO_CARCINOMA_RISK_FACTORS"]).fillna("")
    tc["hbv"] = rf.str.contains("Hepatitis B").astype(float); tc["hcv"] = rf.str.contains("Hepatitis C").astype(float)
    tc["alcohol"] = rf.str.contains("Alcohol").astype(float)
    ish = tc["patient"].map(lg["ISHAK_FIBROSIS_SCORE"])
    tc["cirrhosis"] = ish.map(lambda x: np.nan if pd.isna(x) else float(str(x).startswith("6") or str(x).startswith("5")))
    vi = tc["patient"].map(lg["VASCULAR_INVASION"])
    # Store "Absent" rather than the literal "None", which pandas otherwise reads back as missing.
    tc["mvi_grade"] = vi.replace({"None": "Absent"})
    tc["vi"] = vi.map({"None": 0, "Micro": 1, "Macro": 1})
    tc["vi_definition"] = "recorded_vascular_invasion"
    tc["afp"] = num(tc["patient"].map(lg["AFP_AT_PROCUREMENT"]))
    stg = pc["AJCC_PATHOLOGIC_TUMOR_STAGE"].fillna("").str.upper().str.strip()
    tc["stage3"] = np.where(stg.str.startswith("STAGE III") | stg.str.startswith("STAGE IV"), 2,
                            np.where(stg == "STAGE II", 1, np.where(stg == "STAGE I", 0, np.nan)))
    tc["bclc"] = np.nan
    g = ps.drop_duplicates("patientId").set_index("patientId")["GRADE"]
    tc["grade_high"] = tc["patient"].map(g).map({"G1": 0, "G2": 0, "G3": 1, "G4": 1})
    tc["rfs_m"] = num(pc["DFS_MONTHS"]); tc["rec_status"] = pc["DFS_STATUS"].map({"1:Recurred/Progressed": 1, "0:DiseaseFree": 0})
    tc["os_m"] = num(pc["OS_MONTHS"]); tc["os_status"] = pc["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    tc["ancestry"] = pc["GENETIC_ANCESTRY_LABEL"]
    tc["fga"] = num(tc["patient"].map(ps.drop_duplicates("patientId").set_index("patientId")["FRACTION_GENOME_ALTERED"]))
    tc["tcga_icd_o_3"] = tc["patient"].map(lg["ICD_O_3_HISTOLOGY"])
    tc["tcga_hist_dx"] = tc["patient"].map(lg["HISTOLOGICAL_DIAGNOSIS"])
    tc["tcga_surg_proc"] = tc["patient"].map(lg["DEFINITIVE_SURGICAL_PROCEDURE"])
    tc["tcga_mixed_histology"] = (
        (tc["tcga_icd_o_3"] == "8180/3")
        | tc["tcga_hist_dx"].fillna("").str.contains("Mixed", case=False)
    ).astype(int)
    tc["tcga_transplant"] = tc["tcga_surg_proc"].fillna("").str.contains("Transplant", case=False).astype(int)
    tc["tcga_pure_hcc_resection"] = ((tc["tcga_mixed_histology"] == 0) & (tc["tcga_transplant"] == 0)).astype(int)
    tc["er24"] = er24_from_time(tc["rfs_m"], tc["rec_status"])
    n_all = len(tc)
    tc = tc[tc["oncotree"] == "HCC"].copy()
    seq = set(rd(GEN / "lihc_tcga_pan_can_atlas_2018_sequenced_samples.tsv")["sampleId"].str[:12])
    mut = rd(GEN / "lihc_tcga_pan_can_atlas_2018_expanded_mutations.tsv")
    tc = tc.join(gene_matrix(mut, tc["patient"].tolist()), on="patient")
    tc["sequenced"] = tc["patient"].isin(seq).astype(int)
    tc["cohort"] = "TCGA-LIHC"; tc["track"] = "A"; tc["region"] = "Multi-ethnic (USA)"; tc["platform"] = "WES"; tc["tert_covered"] = 0
    flow["TCGA-LIHC"] = {"n_cbioportal": n_all, "excluded_non_hcc_histology": n_all - len(tc), "n": len(tc),
                         "sequenced": int(tc["sequenced"].sum()), "vi_known": int(tc["vi"].notna().sum()),
                         "vi_none": int((tc["mvi_grade"] == "Absent").sum()), "vi_micro": int((tc["mvi_grade"] == "Micro").sum()),
                         "vi_macro": int((tc["mvi_grade"] == "Macro").sum()), "afp_known": int(tc["afp"].notna().sum()),
                         "dfs_known": int((tc["rfs_m"].notna() & tc["rec_status"].notna()).sum()),
                         "recurred": int((tc["rec_status"] == 1).sum()), "deaths": int((tc["os_status"] == 1).sum()),
                         "er24_determinable": int(tc["er24"].notna().sum()), "er24_events": int((tc["er24"] == 1).sum()),
                         "eur": int((tc["ancestry"] == "EUR").sum()), "eas": int((tc["ancestry"] == "EAS").sum())}
    frames.append(tc)

    # ------------------------------------------------------------------ AMC-Korea (Track B)
    ap = rd(RAW / "validation/lihc_amc_prv_clinical_patient.tsv"); asmp = rd(RAW / "validation/lihc_amc_prv_clinical_sample.tsv")
    am = pd.DataFrame({"patient": ap["patientId"]})
    am["age"] = num(ap["AGE"]); am["cirrhosis_stage"] = num(ap["CIRRHOSIS"]); am["cirrhosis"] = (am["cirrhosis_stage"] == 4).astype(float)
    am["hbv"] = (ap["HISTOLOGICAL_SUBTYPE"] == "HBV").astype(float); am["hcv"] = (ap["HISTOLOGICAL_SUBTYPE"] == "HCV").astype(float)
    gr = am["patient"].map(asmp.set_index("patientId")["GRADE"])
    am["grade_high"] = gr.map({"I": 0, "II": 0, "III": 1, "IIII": 1, "IV": 1})
    am["rfs_m"] = num(ap["DFS_MONTHS"]); am["rec_status"] = ap["DFS_STATUS"].map({"1:Recurred": 1, "0:DiseaseFree": 0})
    am["os_m"] = num(ap["OS_MONTHS"]); am["os_status"] = ap["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    am["er24"] = er24_from_time(am["rfs_m"], am["rec_status"])
    mut = rd(GEN / "lihc_amc_prv_expanded_mutations.tsv")
    am = am.join(gene_matrix(mut, am["patient"].tolist()), on="patient"); am["sequenced"] = 1
    am["cohort"] = "AMC-Korea"; am["track"] = "B"; am["region"] = "East Asia"; am["platform"] = "WES"; am["tert_covered"] = 0
    flow["AMC-Korea"] = {"n": len(am), "recurred": int((am["rec_status"] == 1).sum()), "deaths": int((am["os_status"] == 1).sum()),
                         "er24_determinable": int(am["er24"].notna().sum()), "er24_events": int((am["er24"] == 1).sum()),
                         "median_dfs_m": float(am["rfs_m"].median())}
    frames.append(am)

    # ------------------------------------------------------------------ INSERM-France (Track C)
    ip = rd(RAW / "validation/hcc_inserm_fr_2015_clinical_patient.tsv"); isp = rd(RAW / "validation/hcc_inserm_fr_2015_clinical_sample.tsv").set_index("patientId")
    ins = pd.DataFrame({"patient": ip["patientId"]})
    ins["age"] = num(ip["AGE"]); ins["male"] = (ip["SEX"] == "Male").astype(float)
    ins["etiology"] = ip["ETIOLOGY"]
    ins["hbv"] = ip["ETIOLOGY"].str.contains("HBV").astype(float); ins["hcv"] = ip["ETIOLOGY"].str.contains("HCV").astype(float)
    ins["alcohol"] = ip["ETIOLOGY"].str.contains("Al").astype(float)
    ins["cirrhosis"] = (ip["ISHAK_FIBROSIS_SCORE"] == "F4").astype(float)
    ins["bclc_bc"] = ip["BCLC_STAGE"].map({"[0_A]": 0, "[B_C]": 1})
    ins["afp_gt20"] = ip["SERUM_ALPHA_FOETO_PROTEIN"].map({"<=20": 0, ">20": 1})
    ins["vi"] = ins["patient"].map(isp["VASCULAR_INVASION"]).map({"Yes": 1, "No": 0})
    ins["size_cm"] = num(ins["patient"].map(isp["TUMOR_SIZE"])) / 10.0
    ins["grade_high"] = ins["patient"].map(isp["DIFFERENTIATION"]).map({"III_IV": 1, "I_II": 0})
    mut = rd(GEN / "hcc_inserm_fr_2015_expanded_mutations.tsv")
    ins = ins.join(gene_matrix(mut, ins["patient"].tolist()), on="patient"); ins["sequenced"] = 1
    ins["cohort"] = "INSERM-France"; ins["track"] = "C"; ins["region"] = "Europe"; ins["platform"] = "WES+Sanger TERT"; ins["tert_covered"] = 1
    flow["INSERM-France"] = {"n": len(ins), "vi_known": int(ins["vi"].notna().sum()), "vi_pos": int((ins["vi"] == 1).sum()),
                             "bclc_known": int(ins["bclc_bc"].notna().sum()), "afp_known": int(ins["afp_gt20"].notna().sum())}
    frames.append(ins)

    # ------------------------------------------------------------------ MERiC/Basel (Track D)
    mp = rd(RAW / "validation/hcc_meric_2021_clinical_patient.tsv"); ms = rd(RAW / "validation/hcc_meric_2021_clinical_sample.tsv")
    me = pd.DataFrame({"patient": mp["patientId"]})
    me["age"] = num(mp["AGE"]); me["male"] = (mp["SEX"] == "Male").astype(float)
    me["hbv"] = mp["ULD"].str.contains("Hepatitis B").astype(float); me["hcv"] = mp["ULD"].str.contains("Hepatitis C").astype(float)
    me["alcohol"] = mp["ULD"].str.contains("ALD").astype(float)
    agg = ms.groupby("patientId").agg(mvi=("MVI", lambda s: 1.0 if (s == "Yes").any() else (0.0 if (s == "No").any() else np.nan)),
                                      bclc=("BCLC", "first"), cirr=("CIRRHOSIS", lambda s: 1.0 if (s == "Yes").any() else 0.0),
                                      edm=("EDMONDSON", lambda s: num(s).max()))
    me = me.join(agg, on="patient")
    me["vi"] = me["mvi"]; me["cirrhosis"] = me["cirr"]
    me["stage3"] = me["bclc"].map({"0": 0, "A": 0, "B": 1, "C": 2, "D": 2})
    me["grade_high"] = (me["edm"] >= 3).astype(float)
    me["os_m"] = num(mp["OS_MONTHS"]); me["os_status"] = mp["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    mut = rd(GEN / "hcc_meric_2021_expanded_mutations.tsv")
    me = me.join(gene_matrix(mut, me["patient"].tolist()), on="patient"); me["sequenced"] = 1
    me["cohort"] = "MERiC-Basel"; me["track"] = "D"; me["region"] = "Europe"; me["platform"] = "WES"; me["tert_covered"] = 0
    flow["MERiC-Basel"] = {"n": len(me), "samples": len(ms), "deaths": int((me["os_status"] == 1).sum()),
                           "mvi_pos": int((me["vi"] == 1).sum()), "max_fu_m": float(me["os_m"].max())}
    frames.append(me)

    # ------------------------------------------------------------------ MSK-HCC pure HCC (Track D + TERT)
    mk = rd(RAW / "validation/hcc_msk_2024_pure_hcc_289.tsv")
    sk = pd.DataFrame({"patient": mk["patientId"], "sample": mk["sampleId"]})
    sk["age"] = num(mk["DIAGNOSIS_AGE"]); sk["male"] = (mk["SEX"] == "Male").astype(float)
    sk["viral"] = (mk["VIRAL_HEPATITIS"] == "Yes").astype(float)
    sk["cirrhosis"] = (mk["CIRRHOSIS"] == "Yes").astype(float)
    sk["metastasis"] = mk["METASTASIS"].map({"Yes": 1, "No": 0})
    sk["multifocal"] = mk["MULTIFOCAL_DISEASE"].map({"Yes": 1, "No": 0})
    sk["vi"] = mk["LVI"].map({"Yes": 1, "No": 0})
    sk["curative"] = mk["CURATIVE_INTENT_SURGERY"].map({"Yes": 1, "No": 0})
    sk["sample_type"] = mk["SAMPLE_TYPE"]; sk["panel"] = mk["GENE_PANEL"]
    sk["curative_primary"] = ((sk["curative"] == 1) & (sk["sample_type"] == "Primary")).astype(float)
    sk["size_cm"] = num(mk["TUMOR_SIZE"])
    sk["fga"] = num(mk["FRACTION_GENOME_ALTERED"])
    sk["os_m"] = num(mk["OS_MONTHS"]); sk["os_status"] = mk["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    mut = rd(GEN / "hcc_msk_2024_expanded_mutations.tsv")
    mut = mut[mut["sampleId"].isin(set(sk["sample"]))]
    sk = sk.join(gene_matrix(mut, sk["patient"].tolist()), on="patient"); sk["sequenced"] = 1
    sk["cohort"] = "MSK-HCC"; sk["track"] = "D"; sk["region"] = "USA"; sk["platform"] = "MSK-IMPACT panel"; sk["tert_covered"] = 1
    os_eval = sk["os_m"].notna() & sk["os_status"].notna()
    flow["MSK-HCC"] = {"n": len(sk), "os_known": int(os_eval.sum()),
                       "deaths": int(((sk["os_status"] == 1) & os_eval).sum()),
                       "deaths_missing_time": int(((sk["os_status"] == 1) & sk["os_m"].isna()).sum()),
                       "curative": int((sk["curative"] == 1).sum()),
                       "curative_primary": int((sk["curative_primary"] == 1).sum()),
                       "curative_nonprimary_specimens": int(((sk["curative"] == 1) & (sk["sample_type"] != "Primary")).sum()),
                       "lvi_known": int(sk["vi"].notna().sum()), "lvi_pos": int((sk["vi"] == 1).sum()),
                       "primary_samples": int((sk["sample_type"] == "Primary").sum()),
                       "panels": sk["panel"].value_counts().to_dict()}
    frames.append(sk)

    df = pd.concat(frames, ignore_index=True, sort=False)
    gm_all = df[CORE + EXTENDED + ["TERTp"]].fillna(0).astype(int)
    df["archetype"] = archetype(gm_all)
    df["prolif"] = (df["archetype"] == "Proliferative").astype(int)
    df["ctnnb1_class"] = (df["archetype"] == "CTNNB1").astype(int)
    df["tp53_rb1"] = ((df["TP53"] == 1) | (df["RB1"] == 1)).astype(int)
    df["driver_count"] = df[CORE].sum(axis=1)
    # AFP harmonised to the CLCA assay reporting ceiling (>1210 ng/mL reported as censored values)
    df["logafp"] = np.log10(df["afp"].clip(lower=0, upper=1210) + 1)
    df["afp_ge400"] = np.where(df["afp"].notna(), (df["afp"] >= 400).astype(float), np.nan)
    df.loc[df["cohort"] == "INSERM-France", "afp_ge400"] = np.nan
    # Non-collinear stage indicator (BCLC B/C or AJCC II-IV vs BCLC 0/A or AJCC I)
    df["non_early_stage"] = np.where(df["stage3"].notna(), (df["stage3"] >= 1).astype(float), np.nan)
    if "admin_non_event" not in df.columns:
        df["admin_non_event"] = 0.0
    df["admin_non_event"] = df["admin_non_event"].fillna(0.0)
    # Histologic M0 is limited to CLCA grade M0 and TCGA recorded absence of vascular invasion.
    df["m0_histologic"] = np.nan
    df.loc[(df["cohort"] == "CLCA") & (df["mvi_grade"] == "M0"), "m0_histologic"] = 1.0
    df.loc[(df["cohort"] == "CLCA") & (df["mvi_grade"].isin(["M1", "M2"])), "m0_histologic"] = 0.0
    df.loc[(df["cohort"] == "TCGA-LIHC") & (df["mvi_grade"] == "Absent"), "m0_histologic"] = 1.0
    df.loc[(df["cohort"] == "TCGA-LIHC") & (df["mvi_grade"].isin(["Micro", "Macro"])), "m0_histologic"] = 0.0
    # Discrete routine-panel CNAs where available (AMC-Korea, TCGA-LIHC, MSK-HCC)
    df["cna_profiled"] = 0
    for col in ("cna_11q13", "cna_MYC", "cna_CDKN2A"):
        df[col] = np.nan
    for st, coh in [("lihc_amc_prv", "AMC-Korea"), ("lihc_tcga_pan_can_atlas_2018", "TCGA-LIHC"), ("hcc_msk_2024", "MSK-HCC")]:
        cna = rd(GEN / f"{st}_discrete_cna.tsv")
        cna["alteration"] = num(cna["alteration"])
        prof = set(rd(GEN / f"{st}_cna_samples.tsv")["sampleId"])
        mask = df["cohort"] == coh
        if coh == "MSK-HCC":
            prof_p = set(df.loc[mask & df["sample"].isin(prof), "patient"])
            cna = cna[cna["sampleId"].isin(set(df.loc[mask, "sample"]))]
        else:
            prof_p = set(s[:12] if coh == "TCGA-LIHC" else s for s in prof) & set(df.loc[mask, "patient"])
        pmask = mask & df["patient"].isin(prof_p)
        df.loc[pmask, "cna_profiled"] = 1
        amp_11 = set(cna.loc[cna["gene"].isin(["CCND1", "FGF19"]) & (cna["alteration"] == 2), "patientId"])
        amp_myc = set(cna.loc[(cna["gene"] == "MYC") & (cna["alteration"] == 2), "patientId"])
        del_cdkn = set(cna.loc[(cna["gene"] == "CDKN2A") & (cna["alteration"] == -2), "patientId"])
        df.loc[pmask, "cna_11q13"] = df.loc[pmask, "patient"].isin(amp_11).astype(float)
        df.loc[pmask, "cna_MYC"] = df.loc[pmask, "patient"].isin(amp_myc).astype(float)
        df.loc[pmask, "cna_CDKN2A"] = df.loc[pmask, "patient"].isin(del_cdkn).astype(float)
    # Competing death only when recurrence follow-up ends at death (within 1.5 months).
    # A short disease-free censor date followed by a much later death is recurrence censoring,
    # not a competing death at the early censor date (AMC-Korea H093030: DFS 0.2 months, OS 19.5 months).
    gap = df["os_m"] - df["rfs_m"]
    aligned_death = (
        (df["rec_status"] == 0) & (df["os_status"] == 1)
        & df["rfs_m"].notna() & df["os_m"].notna() & (gap.abs() <= 1.5)
    )
    unaligned_death = (
        (df["rec_status"] == 0) & (df["os_status"] == 1)
        & df["rfs_m"].notna() & df["os_m"].notna() & (gap > 1.5)
    )
    df["death_no_rec"] = aligned_death.astype(int)
    df["death_unaligned"] = unaligned_death.astype(int)
    flow["competing_death_audit"] = {
        "rule": "non-recurrence death counted only when OS and RFS times agree within 1.5 months",
        "aligned_deaths": int(aligned_death.sum()),
        "unaligned_excluded": int(unaligned_death.sum()),
        "unaligned_by_cohort": {k: int(v) for k, v in df.loc[unaligned_death].groupby("cohort").size().items()},
    }
    # Hard censoring-integrity assertions
    assert ((df["cohort"] == "CLCA") & (df["rec_status"] == 0) & df["er24"].notna()).sum() == 0, \
        "HARD ASSERTION FAILED: CLCA un-dated disease-free controls coded as confirmed er24 negatives!"
    dated_neg = df[df["cohort"].isin(["CHCC-HBV", "TCGA-LIHC", "AMC-Korea"]) & (df["er24"] == 0)]
    assert (dated_neg["rfs_m"] >= ER_MONTHS).all(), \
        "HARD ASSERTION FAILED: known_negative without followup >= 24m!"
    clca_neg = df[(df["cohort"] == "CLCA") & (df["er24"] == 0)]
    assert ((clca_neg["rec_status"] == 1) & (clca_neg["rfs_m"] > 730 / 30.4375)).all(), \
        "HARD ASSERTION FAILED: CLCA verified negative not a confirmed >24m late recurrence!"

    df.to_csv(RES / "analysis_dataset.csv", index=False)
    flow["total_patients"] = int(len(df))
    flow["total_cbioportal_six"] = int(sum(flow[k]["n"] for k in ["CLCA", "AMC-Korea", "INSERM-France", "MERiC-Basel", "MSK-HCC"]) + flow["TCGA-LIHC"]["n_cbioportal"])
    flow["total_seven_registered"] = flow["total_cbioportal_six"] + flow["CHCC-HBV"]["n"]
    flow["total_analysed_after_histology_exclusion"] = int(len(df))
    (RES / "cohort_flow.json").write_text(json.dumps(flow, indent=2, default=str))
    print(json.dumps(flow, indent=1, default=str))
    print(df.groupby("cohort")["archetype"].value_counts().unstack())


if __name__ == "__main__":
    main()
