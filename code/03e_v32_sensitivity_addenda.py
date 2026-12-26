#!/usr/bin/env python3
"""
Article 14 (v3.2.1 Critical Arbitration Addenda) — Deterministic Supplementary Audits
Preserves 100% of existing v32_stats_ledger.json primary/sensitivity/dual-engine outputs
and appends empirically verified arbitration addenda:
  1. TCGA complete-case selection audit (369 -> 363 -> 312 -> 309 -> 223; 223 vs 86 comparison)
  2. Validation-valid outcome-blind predictor-only TCGA multiple imputation (m=10, Rubin 95% CI)
  3. Sample-size-weighted cohort-standardized pooled DCA (20%, 30%, 40%)
  4. Unconditional cohort-only patient bootstrap sensitivity (B=500 in R 4.5.3 cmprsk)
  5. CLCA M0/M1 combined denominators & administrative-cutoff (2021-09-30) eligibility flow
  6. TCGA histology/R0/neoadjuvant/time-origin verification audit
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
RES = ROOT / "_WORK/03_results"
CODE = ROOT / "_WORK/02_code"

SEED = 20261211
TAU = 24.0
BASE_A = ["non_early_stage", "vi", "logafp"]
GEN = ["prolif", "ctnnb1_class"]
FULL_A = BASE_A + GEN


def load_v32py():
    spec = importlib.util.spec_from_file_location("v32py", CODE / "03d_v32_dual_engine_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_unconditional_boot_r() -> dict:
    r_code = r"""
suppressPackageStartupMessages({ library(cmprsk); library(survival); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
csv_path <- args[1]
d <- read.csv(csv_path, stringsAsFactors = FALSE)
TAU <- 24.0; SEED <- 20261211L
base_vars <- c("non_early_stage", "vi", "logafp")
full_vars <- c(base_vars, "prolif", "ctnnb1_class")
prep <- function(coh) {
  x <- d[d$cohort == coh & d$sequenced == 1, ]
  x <- x[complete.cases(x[, c(full_vars, "rfs_m", "rec_status")]), ]
  x$full_status <- ifelse(x$rec_status == 1, 1L, ifelse(x$death_no_rec == 1, 2L, 0L))
  x$tt24 <- pmin(x$rfs_m, TAU)
  x$st24 <- ifelse(x$rec_status == 1 & x$rfs_m <= TAU, 1L, ifelse(x$death_no_rec == 1 & x$rfs_m <= TAU, 2L, 0L))
  x
}
ch <- prep("CHCC-HBV"); tc <- prep("TCGA-LIHC")
predict_cif_at <- function(fit, covmat, tau = 24.0) {
  pr <- predict(fit, cov1 = as.matrix(covmat))
  idx <- which(pr[, 1] <= tau + 1e-12)
  if (length(idx) == 0) return(rep(0.0, nrow(covmat)))
  as.numeric(pr[max(idx), -1, drop = TRUE])
}
km_G <- function(times, full_status, tau = 24.0) {
  ut <- sort(unique(times)); surv <- numeric(length(ut)); s <- 1.0
  for (k in seq_along(ut)) {
    tk <- ut[k]; dc <- sum(times == tk & full_status == 0L)
    nr <- sum(times > tk | (times == tk & full_status == 0L))
    if (dc > 0L && nr > 0L) s <- s * (1.0 - dc / nr)
    surv[k] <- s
  }
  Gm <- sapply(times, function(ti) { idx <- which(ut < ti - 1e-12); if (length(idx)==0L) 1.0 else surv[max(idx)] })
  it <- which(ut <= tau + 1e-12); Gt <- if (length(it)==0L) 1.0 else surv[max(it)]
  list(Gm = pmax(Gm, 0.05), Gt = max(Gt, 0.05))
}
ipcw_eval <- function(times, fst, rp, strata, tau = 24.0) {
  w <- numeric(length(times))
  for (sv in unique(strata)) {
    ix <- which(strata == sv); cw <- km_G(times[ix], fst[ix], tau)
    w[ix] <- ifelse(fst[ix] != 0L & times[ix] <= tau, 1/cw$Gm, ifelse(times[ix] > tau, 1/cw$Gt, 0))
  }
  ic <- fst == 1L & times <= tau; ik <- (fst == 2L & times <= tau) | (times > tau)
  yi <- as.numeric(ic)
  br <- sum(w * (yi - rp)^2) / length(times)
  dm <- outer(rp[ic], rp[ik], "-"); cm <- ifelse(dm > 0, 1, ifelse(dm == 0, 0.5, 0))
  auc <- sum(outer(w[ic], w[ik], "*") * cm) / sum(outer(w[ic], w[ik], "*"))
  c(auc = auc, brier = br)
}
aj_cif <- function(tt, fst, tau = 24.0) {
  t2 <- pmin(tt, tau); s2 <- ifelse(fst==1L & tt<=tau, 1L, ifelse(fst==2L & tt<=tau, 2L, 0L))
  if (sum(s2==1L)==0L) return(0.0)
  ci <- cuminc(t2, s2, cencode=0); est <- timepoints(ci, times=tau)$est["1 1", 1]
  if (is.na(est)) est <- tail(ci[["1 1"]]$est, 1)
  as.numeric(est)
}
cr_nb <- function(tt, fst, rp, pt, tau = 24.0) {
  sel <- rp >= pt; if (!any(sel)) return(0.0)
  c1 <- aj_cif(tt[sel], fst[sel], tau)
  mean(sel) * (c1 - (1 - c1) * pt / (1 - pt))
}
set.seed(SEED + 777L)
B <- 500L
X0c <- as.matrix(ch[, base_vars]); X1c <- as.matrix(ch[, full_vars])
X0t <- as.matrix(tc[, base_vars]); X1t <- as.matrix(tc[, full_vars])
da <- rep(NA_real_, B); db <- rep(NA_real_, B); dnb <- rep(NA_real_, B); dnb_std <- rep(NA_real_, B)
for (b in seq_len(B)) {
  ic <- sample.int(nrow(ch), nrow(ch), replace = TRUE)
  it <- sample.int(nrow(tc), nrow(tc), replace = TRUE)
  tryCatch({
    f0c <- crr(ch$tt24[ic], ch$st24[ic], X0c[ic,,drop=FALSE], gtol=1e-8, maxiter=60)
    f1c <- crr(ch$tt24[ic], ch$st24[ic], X1c[ic,,drop=FALSE], gtol=1e-8, maxiter=60)
    f0t <- crr(tc$tt24[it], tc$st24[it], X0t[it,,drop=FALSE], gtol=1e-8, maxiter=60)
    f1t <- crr(tc$tt24[it], tc$st24[it], X1t[it,,drop=FALSE], gtol=1e-8, maxiter=60)
    if (!all(c(f0c$converged, f1c$converged, f0t$converged, f1t$converged))) next
    p0t <- predict_cif_at(f0c, X0t[it,,drop=FALSE], TAU); p1t <- predict_cif_at(f1c, X1t[it,,drop=FALSE], TAU)
    p0c <- predict_cif_at(f0t, X0c[ic,,drop=FALSE], TAU); p1c <- predict_cif_at(f1t, X1c[ic,,drop=FALSE], TAU)
    at <- c(tc$rfs_m[it], ch$rfs_m[ic]); ast <- c(tc$full_status[it], ch$full_status[ic])
    ac <- c(rep("TCGA", length(it)), rep("CHCC", length(ic)))
    e0 <- ipcw_eval(at, ast, c(p0t, p0c), ac); e1 <- ipcw_eval(at, ast, c(p1t, p1c), ac)
    da[b] <- e1["auc"] - e0["auc"]; db[b] <- e1["brier"] - e0["brier"]
    dnb[b] <- cr_nb(at, ast, c(p1t, p1c), 0.30) - cr_nb(at, ast, c(p0t, p0c), 0.30)
    nb_tc_d <- cr_nb(tc$rfs_m[it], tc$full_status[it], p1t, 0.30) - cr_nb(tc$rfs_m[it], tc$full_status[it], p0t, 0.30)
    nb_ch_d <- cr_nb(ch$rfs_m[ic], ch$full_status[ic], p1c, 0.30) - cr_nb(ch$rfs_m[ic], ch$full_status[ic], p0c, 0.30)
    dnb_std[b] <- (length(it)*nb_tc_d + length(ic)*nb_ch_d) / length(at)
  }, error = function(e) NULL)
}
smm <- function(v) {
  v <- v[is.finite(v)]
  q <- as.numeric(quantile(v, c(0.025, 0.975), names = FALSE))
  p <- min(1.0, 2.0 * min((sum(v <= 0) + 1.0) / (length(v) + 1.0), (sum(v >= 0) + 1.0) / (length(v) + 1.0)))
  list(n = length(v), lo = q[1], hi = q[2], mean = mean(v), sd = sd(v), p_two_sided = p)
}
cat(toJSON(list(
  B = B,
  seed = SEED + 777L,
  d_auc_pl_raw = smm(da),
  d_brier_pl_raw = smm(db),
  d_nb30_pl_raw = smm(dnb),
  d_nb30_cohort_std = smm(dnb_std)
), auto_unbox = TRUE, digits = NA))
"""
    env = dict(os.environ)
    env["R_LIBS_USER"] = "."
    proc = subprocess.run(
        ["/opt/homebrew/bin/Rscript", "-e", r_code, str(RES / "analysis_dataset.csv")],
        env=env, capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout.strip())


def main() -> None:
    v32py = load_v32py()
    df = pd.read_csv(RES / "analysis_dataset.csv")
    ledger_p = RES / "v32_stats_ledger.json"
    L = json.loads(ledger_p.read_text(encoding="utf-8"))

    # 1. TCGA complete-case selection & histology/R0/time-origin audit
    tc = df[df["cohort"] == "TCGA-LIHC"].copy()
    tc_seq = tc[tc["sequenced"] == 1].copy()
    tc_dfs_ge0 = tc_seq[tc_seq["rfs_m"].notna() & tc_seq["rec_status"].notna()].copy()
    tc_dated = tc_dfs_ge0[tc_dfs_ge0["rfs_m"] > 0].copy()
    tc_cc = tc_dated.dropna(subset=BASE_A).copy()
    ex = tc_dated[~tc_dated["patient"].isin(tc_cc["patient"])].copy()

    for sub in (tc_cc, ex, tc_dated):
        sub["full_status"] = np.where(sub["rec_status"] == 1, 1, np.where(sub["death_no_rec"] == 1, 2, 0)).astype(int)

    def _summ(sub):
        rec24 = int(((sub["rec_status"] == 1) & (sub["rfs_m"] <= TAU)).sum())
        comp24 = int(((sub["death_no_rec"] == 1) & (sub["rfs_m"] <= TAU)).sum())
        cens24 = int(((sub["rec_status"] == 0) & (sub["death_no_rec"] == 0) & (sub["rfs_m"] <= TAU)).sum())
        return {
            "n": int(len(sub)),
            "age_median": float(sub["age"].median()),
            "prolif_n": int(sub["prolif"].sum()),
            "prolif_pct": float(100.0 * sub["prolif"].mean()),
            "stage_known": int(sub["non_early_stage"].notna().sum()),
            "stage_non_early_n": int((sub["non_early_stage"] == 1).sum()),
            "stage_non_early_pct": float(100.0 * sub["non_early_stage"].mean()),
            "vi_known": int(sub["vi"].notna().sum()),
            "vi_pos_n": int((sub["vi"] == 1).sum()),
            "vi_pos_pct": float(100.0 * sub["vi"].mean()),
            "rec24": rec24,
            "comp24": comp24,
            "cens24": cens24,
            "aj_cif24_pct": float(100.0 * v32py.aj_cif_python(sub["rfs_m"].values, sub["full_status"].values, TAU)),
        }

    inc_s, exc_s = _summ(tc_cc), _summ(ex)
    tcga_cc_audit = {
        "n_oncotree_hcc": int(len(tc)),
        "n_sequenced": int(len(tc_seq)),
        "n_dated_dfs_ge0": int(len(tc_dfs_ge0)),
        "n_zero_time_excluded": int(len(tc_dfs_ge0) - len(tc_dated)),
        "n_dated_dfs_gt0": int(len(tc_dated)),
        "n_complete_covariate": int(len(tc_cc)),
        "n_excluded_missing_covars": int(len(ex)),
        "missing_counts_among_86": {
            "afp": int(ex["logafp"].isna().sum()),
            "vi": int(ex["vi"].isna().sum()),
            "stage": int(ex["non_early_stage"].isna().sum()),
        },
        "included_223": inc_s,
        "excluded_86": exc_s,
        "p_age_mw": float(stats.mannwhitneyu(tc_cc["age"].dropna(), ex["age"].dropna()).pvalue),
        "p_stage_fisher": float(stats.fisher_exact([
            [inc_s["stage_non_early_n"], inc_s["stage_known"] - inc_s["stage_non_early_n"]],
            [exc_s["stage_non_early_n"], exc_s["stage_known"] - exc_s["stage_non_early_n"]],
        ])[1]),
        "p_vi_fisher": float(stats.fisher_exact([
            [inc_s["vi_pos_n"], inc_s["vi_known"] - inc_s["vi_pos_n"]],
            [exc_s["vi_pos_n"], exc_s["vi_known"] - exc_s["vi_pos_n"]],
        ])[1]),
        "p_prolif_fisher": float(stats.fisher_exact([
            [inc_s["prolif_n"], inc_s["n"] - inc_s["prolif_n"]],
            [exc_s["prolif_n"], exc_s["n"] - exc_s["prolif_n"]],
        ])[1]),
        "p_rec24_fisher": float(stats.fisher_exact([
            [inc_s["rec24"], inc_s["n"] - inc_s["rec24"]],
            [exc_s["rec24"], exc_s["n"] - exc_s["rec24"]],
        ])[1]),
        "tcga_all369_mixed_histology": int(tc["tcga_mixed_histology"].sum()),
        "tcga_all369_transplant": int(tc["tcga_transplant"].sum()),
        "tcga_cc223_mixed_8180_3": int(tc_cc["tcga_mixed_histology"].sum()),
        "tcga_cc223_transplant": int(tc_cc["tcga_transplant"].sum()),
    }

    # Verify R0 / neoadjuvant / DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS directly from raw files
    pc = pd.read_csv(RAW / "validation/lihc_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", dtype=str)
    lg = pd.read_csv(RAW / "validation/lihc_tcga_clinical_patient.tsv", sep="\t", dtype=str)
    pc_cc = pc[pc["patientId"].isin(tc_cc["patient"])]
    lg_cc = lg[lg["patientId"].isin(tc_cc["patient"])]
    tcga_cc_audit["tcga_cc223_r0_count"] = int((lg_cc["RESIDUAL_TUMOR"] == "R0").sum())
    tcga_cc_audit["tcga_cc223_neoadj_no_count"] = int((lg_cc["HISTORY_NEOADJUVANT_TRTYN"] == "No").sum())
    tcga_cc_audit["tcga_cc223_days_to_dx_zero_count"] = int((pc_cc["DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS"] == "0").sum())

    # 2. Validation-valid outcome-blind predictor-only TCGA MI (m = 10, Rubin's-rule 95% CI)
    ch = df[(df["cohort"] == "CHCC-HBV") & (df["sequenced"] == 1)].dropna(subset=FULL_A + ["rfs_m", "rec_status"]).copy()
    ch["full_status"] = np.where(ch["rec_status"] == 1, 1, np.where(ch["death_no_rec"] == 1, 2, 0)).astype(int)
    ch["tt24"] = np.minimum(ch["rfs_m"].values, TAU)
    ch["st24"] = np.where((ch["rec_status"] == 1) & (ch["rfs_m"] <= TAU), 1,
                 np.where((ch["death_no_rec"] == 1) & (ch["rfs_m"] <= TAU), 2, 0)).astype(int)
    f0_ch = v32py.fit_fine_gray_python(ch["tt24"], ch["st24"], ch[BASE_A])
    f1_ch = v32py.fit_fine_gray_python(ch["tt24"], ch["st24"], ch[FULL_A])

    imp_cols = BASE_A + GEN + ["age", "grade_high"]  # STRICTLY outcome-blind at validation time
    rng = np.random.default_rng(SEED)
    mi_a0, mi_a1, mi_d, mi_b0, mi_b1, within_vars = [], [], [], [], [], []
    rt = tc_dated["rfs_m"].values
    stt = tc_dated["full_status"].values
    n_t = len(tc_dated)
    for mm in range(10):
        imp = IterativeImputer(sample_posterior=True, random_state=SEED + mm, max_iter=25)
        Z = pd.DataFrame(imp.fit_transform(tc_dated[imp_cols]), columns=imp_cols, index=tc_dated.index)
        Z["non_early_stage"] = Z["non_early_stage"].round().clip(0, 1)
        Z["vi"] = Z["vi"].round().clip(0, 1)
        Z["logafp"] = Z["logafp"].clip(0, np.log10(1211))
        p0 = v32py.predict_cif_python(f0_ch, Z[BASE_A], TAU)
        p1 = v32py.predict_cif_python(f1_ch, Z[FULL_A], TAU)
        e0 = v32py.cr_ipcw_eval_python(rt, stt, p0, tau=TAU)
        e1 = v32py.cr_ipcw_eval_python(rt, stt, p1, tau=TAU)
        mi_a0.append(e0["ipcw_auc"])
        mi_a1.append(e1["ipcw_auc"])
        mi_d.append(e1["ipcw_auc"] - e0["ipcw_auc"])
        mi_b0.append(e0["ipcw_brier"])
        mi_b1.append(e1["ipcw_brier"])
        # Within-imputation sampling variance (200 patient bootstraps) for Rubin's rules
        bd = []
        for _ in range(200):
            ix = rng.integers(0, n_t, n_t)
            if np.sum((stt[ix] == 1) & (rt[ix] <= TAU)) < 5:
                continue
            eb0 = v32py.cr_ipcw_eval_python(rt[ix], stt[ix], p0[ix], tau=TAU)
            eb1 = v32py.cr_ipcw_eval_python(rt[ix], stt[ix], p1[ix], tau=TAU)
            bd.append(eb1["ipcw_auc"] - eb0["ipcw_auc"])
        within_vars.append(float(np.var(bd, ddof=1)))

    m_imp = 10
    W_var = float(np.mean(within_vars))
    B_var = float(np.var(mi_d, ddof=1))
    T_var = W_var + (1.0 + 1.0 / m_imp) * B_var
    se_rubin = float(np.sqrt(T_var))
    d_mean = float(np.mean(mi_d))
    p_rubin = float(2.0 * stats.norm.sf(abs(d_mean / se_rubin)))

    tcga_mi_outcome_blind = {
        "n": int(n_t),
        "events24": int(((stt == 1) & (rt <= TAU)).sum()),
        "comp_deaths24": int(((stt == 2) & (rt <= TAU)).sum()),
        "imputation_variables": imp_cols,
        "outcome_blind_at_validation": True,
        "m": m_imp,
        "auc_base": float(np.mean(mi_a0)),
        "auc_enh": float(np.mean(mi_a1)),
        "d_auc": d_mean,
        "d_auc_range": [float(np.min(mi_d)), float(np.max(mi_d))],
        "d_auc_rubin_se": se_rubin,
        "d_auc_rubin_ci": [float(d_mean - 1.96 * se_rubin), float(d_mean + 1.96 * se_rubin)],
        "d_auc_rubin_p": p_rubin,
        "brier_base": float(np.mean(mi_b0)),
        "brier_enh": float(np.mean(mi_b1)),
        "d_brier": float(np.mean(mi_b1) - np.mean(mi_b0)),
    }

    # 3. Sample-size-weighted cohort-standardized DCA (20%, 30%, 40%)
    pr = L["r_competing_risk"]["primary_bidirectional"]
    w_tc = pr["chcc_to_tcga_raw"]["n"] / pr["pooled_raw"]["n"]
    w_ch = pr["tcga_to_chcc_raw"]["n"] / pr["pooled_raw"]["n"]
    dca_std = {}
    for tk in ("0.20", "0.30", "0.40"):
        dca_std[tk] = {
            k: float(w_tc * pr["chcc_to_tcga_raw"]["nb"][tk][k] + w_ch * pr["tcga_to_chcc_raw"]["nb"][tk][k])
            for k in ("all", "base", "enh", "delta")
        }

    # 4. Unconditional cohort-only patient bootstrap sensitivity (R 4.5.3 cmprsk, B=500)
    uncond_boot = run_unconditional_boot_r()

    # 5. CLCA M0/M1 combined denominators & administrative-cutoff flow
    cl = df[df["cohort"] == "CLCA"].copy()
    cl_m = cl[cl["vi"].notna()].copy()
    m01_mask = cl_m["mvi_grade"].isin(["M0", "M1"])
    m2_mask = cl_m["mvi_grade"] == "M2"
    clca_m01 = {}
    for g in ("prolif", "tp53_rb1", "CTNNB1"):
        clca_m01[g] = {
            "m01_pos": int(cl_m.loc[m01_mask, g].sum()),
            "m01_n": int(m01_mask.sum()),
            "m01_pct": float(100.0 * cl_m.loc[m01_mask, g].mean()),
            "m2_pos": int(cl_m.loc[m2_mask, g].sum()),
            "m2_n": int(m2_mask.sum()),
            "m2_pct": float(100.0 * cl_m.loc[m2_mask, g].mean()),
        }

    c_adm_all = cl[cl["er24_admin_primary"].notna()]
    c_adm_cc = c_adm_all.dropna(subset=BASE_A)
    clca_admin_flow = {
        "n_total": int(len(cl)),
        "n_missing_rec_status": int(cl["rec_status"].isna().sum()),
        "n_rec_status_known": int(cl["rec_status"].notna().sum()),
        "n_dated_rec_le24m": int(((cl["rec_status"] == 1) & (cl["er24"] == 1)).sum()),
        "n_dated_rec_gt24m": int(((cl["rec_status"] == 1) & (cl["er24"] == 0)).sum()),
        "n_undated_df_total": int((cl["rec_status"] == 0).sum()),
        "admin_cutoff_date": "2021-09-30",
        "op_date_min": L["cohort_flow"]["CLCA"]["op_date_min"],
        "op_date_max": L["cohort_flow"]["CLCA"]["op_date_max"],
        "n_undated_df_ge24m_admin": int(((cl["rec_status"] == 0) & (cl["admin_fu_m"] >= TAU)).sum()),
        "n_undated_df_lt24m_admin": int(((cl["rec_status"] == 0) & (cl["admin_fu_m"] < TAU)).sum()),
        "n_admin_eligible": int(len(c_adm_all)),
        "n_excluded_missing_mvi": int(len(c_adm_all) - len(c_adm_cc)),
        "n_admin_complete_covars": int(len(c_adm_cc)),
        "n_events_le24m": int((c_adm_cc["er24_admin_primary"] == 1).sum()),
        "n_controls_total": int((c_adm_cc["er24_admin_primary"] == 0).sum()),
        "n_controls_dated_gt24m": int(((c_adm_cc["rec_status"] == 1) & (c_adm_cc["er24_admin_primary"] == 0)).sum()),
        "n_controls_undated_df_assumed": int(((c_adm_cc["rec_status"] == 0) & (c_adm_cc["er24_admin_primary"] == 0)).sum()),
    }

    L["arbitration_addenda"] = {
        "tcga_complete_case_audit": tcga_cc_audit,
        "tcga_mi_outcome_blind_cr": tcga_mi_outcome_blind,
        "pooled_dca_cohort_standardized": dca_std,
        "unconditional_bootstrap_500": uncond_boot,
        "clca_m2_m01_combined": clca_m01,
        "clca_admin_flow": clca_admin_flow,
    }
    ledger_p.write_text(json.dumps(L, indent=2), encoding="utf-8")
    print("Appended arbitration_addenda to v32_stats_ledger.json cleanly!")
    print(json.dumps(L["arbitration_addenda"], indent=2))


if __name__ == "__main__":
    main()
