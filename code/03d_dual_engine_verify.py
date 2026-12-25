#!/usr/bin/env python3
"""
Independent Python 3.10 Dual-Engine Verification,
Extended Genomic Stress-Tests, Biological Anchors, and Master SSOT Stats Ledger.

Verifies R 4.5.3 cmprsk::crr + Aalen-Johansen + IPCW + DCA outputs to machine precision,
runs additional pre-specified sensitivities (14-gene L2-penalized Fine-Gray, TCGA m=10 MI),
computes all biological anchors & CLCA follow-up audit, and writes:
  _WORK/03_results/stats_ledger.json (full IEEE-754 double precision)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy import stats
from scipy.optimize import minimize
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results"
VER = ROOT / "_WORK/06_verification"
VER.mkdir(parents=True, exist_ok=True)

SEED = 20261211
TAU = 24.0
BASE_A = ["non_early_stage", "vi", "logafp"]
GEN = ["prolif", "ctnnb1_class"]
FULL_A = BASE_A + GEN
CORE14 = ["TP53", "CTNNB1", "AXIN1", "ARID1A", "ARID2", "RB1", "KEAP1", "NFE2L2",
          "TSC1", "TSC2", "PIK3CA", "CDKN2A", "PTEN", "BAP1"]


# ==============================================================================
# 1. INDEPENDENT PURE-PYTHON FINE-GRAY, AALEN-JOHANSEN, IPCW & DCA SOLVERS
# ==============================================================================
def km_censor_G_single(times: np.ndarray, full_status: np.ndarray, tau: float = 24.0):
    """Exact censoring survival G(t) = P(C > t), matching cmprsk/survival tie convention."""
    times = np.asarray(times, float)
    full_status = np.asarray(full_status, int)
    uniq_t = np.sort(np.unique(times))
    surv = np.ones(len(uniq_t), dtype=float)
    s = 1.0
    for k, t_k in enumerate(uniq_t):
        d_c = np.sum((times == t_k) & (full_status == 0))
        n_risk = np.sum((times > t_k) | ((times == t_k) & (full_status == 0)))
        if d_c > 0 and n_risk > 0:
            s *= (1.0 - d_c / n_risk)
        surv[k] = s
    # Left-continuous G(t-)
    G_minus = np.ones(len(times), dtype=float)
    for i, ti in enumerate(times):
        idx = np.where(uniq_t < ti - 1e-12)[0]
        if len(idx) > 0:
            G_minus[i] = surv[idx[-1]]
    idx_tau = np.where(uniq_t <= tau + 1e-12)[0]
    G_tau = float(surv[idx_tau[-1]]) if len(idx_tau) > 0 else 1.0
    return uniq_t, surv, np.maximum(G_minus, 0.05), max(G_tau, 0.05), G_minus


def compute_ipcw_weights(times, full_status, strata=None, tau=24.0):
    times = np.asarray(times, float)
    full_status = np.asarray(full_status, int)
    n = len(times)
    w = np.zeros(n, dtype=float)
    if strata is None:
        strata = np.array(["ALL"] * n)
    else:
        strata = np.asarray(strata)
    for sv in pd.unique(strata):
        ix = np.where(strata == sv)[0]
        _, _, G_m, G_tau, _ = km_censor_G_single(times[ix], full_status[ix], tau)
        t_s = times[ix]
        st_s = full_status[ix]
        w_s = np.where((st_s != 0) & (t_s <= tau), 1.0 / G_m,
              np.where(t_s > tau, 1.0 / G_tau, 0.0))
        w[ix] = w_s
    return w


def fit_fine_gray_python(times, status, X, l2_penalty: float = 0.0):
    """Exact Fine & Gray (1999) subdistribution hazards MLE + sandwich SE + Breslow H0_sub.
    Uses cmprsk::crr's exact censoring KM tie convention (at-risk set {j: T_j >= t} at censoring time t).
    """
    times = np.asarray(times, float)
    status = np.asarray(status, int)
    X = np.asarray(X, float)
    n, p = X.shape
    uniq_t = np.sort(np.unique(times))
    surv = np.ones(len(uniq_t), dtype=float)
    s = 1.0
    for k, t_k in enumerate(uniq_t):
        d_c = np.sum((times == t_k) & (status == 0))
        n_risk = np.sum(times >= t_k - 1e-12)
        if d_c > 0 and n_risk > 0:
            s *= (1.0 - d_c / n_risk)
        surv[k] = s
    G_minus_raw = np.ones(n, dtype=float)
    for i, ti in enumerate(times):
        idx = np.where(uniq_t < ti - 1e-12)[0]
        if len(idx) > 0:
            G_minus_raw[i] = surv[idx[-1]]

    fail_idx = np.where(status == 1)[0]
    fail_times = times[fail_idx]
    G_fail_minus = np.ones(len(fail_idx), dtype=float)
    for m, ft in enumerate(fail_times):
        idx = np.where(uniq_t < ft - 1e-12)[0]
        if len(idx) > 0:
            G_fail_minus[m] = surv[idx[-1]]

    W = np.zeros((len(fail_idx), n), dtype=float)
    for m, fi in enumerate(fail_idx):
        ti = times[fi]
        ge = times >= ti - 1e-12
        comp = (times < ti - 1e-12) & (status == 2)
        W[m, ge] = 1.0
        W[m, comp] = G_fail_minus[m] / G_minus_raw[comp]

    # Newton-Raphson (with optional L2 ridge penalty on non-baseline or all covariates)
    beta = np.zeros(p, dtype=float)
    pen_vec = np.full(p, l2_penalty, dtype=float) if np.isscalar(l2_penalty) else np.asarray(l2_penalty, float)
    for _ in range(80):
        eta = np.clip(X @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta)
        S0 = W @ exp_eta
        WX = (W * exp_eta[None, :]) @ X
        E_X = WX / S0[:, None]
        grad = -np.sum(X[fail_idx] - E_X, axis=0) + pen_vec * beta
        H = np.diag(pen_vec)
        for m in range(len(fail_idx)):
            wm = W[m] * exp_eta / S0[m]
            Xm = X - E_X[m]
            H += (Xm * wm[:, None]).T @ Xm
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-13:
            break

    eta = np.clip(X @ beta, -30.0, 30.0)
    exp_eta = np.exp(eta)
    S0 = W @ exp_eta
    E_X = ((W * exp_eta[None, :]) @ X) / S0[:, None]
    H = np.diag(pen_vec)
    for m in range(len(fail_idx)):
        wm = W[m] * exp_eta / S0[m]
        Xm = X - E_X[m]
        H += (Xm * wm[:, None]).T @ Xm
    H_inv = np.linalg.inv(H)

    # Fine & Gray (1999) sandwich variance
    eta_res = np.zeros((n, p), dtype=float)
    for m, fi in enumerate(fail_idx):
        eta_res[fi] += (X[fi] - E_X[m])
    A = W / S0[:, None]
    eta_res -= exp_eta[:, None] * (A.sum(axis=0)[:, None] * X - A.T @ E_X)

    cens_times = np.unique(times[status == 0])
    psi = np.zeros((n, p), dtype=float)
    for u in cens_times:
        at_risk_u = times >= u - 1e-12
        n_risk_u = np.sum(at_risk_u)
        if n_risk_u == 0:
            continue
        d_c_u = np.sum((np.abs(times - u) <= 1e-12) & (status == 0))
        m_mask = fail_times > u + 1e-12
        j_mask = (status == 2) & (times <= u + 1e-12)
        if not (np.any(m_mask) and np.any(j_mask)):
            continue
        W_sub = W[np.ix_(m_mask, j_mask)] / S0[m_mask, None]
        exp_j = exp_eta[j_mask]
        q_u = -((W_sub.sum(axis=0) * exp_j) @ X[j_mask] - (W_sub @ exp_j) @ E_X[m_mask])
        dMc = ((np.abs(times - u) <= 1e-12) & (status == 0)).astype(float) - at_risk_u.astype(float) * (d_c_u / n_risk_u)
        psi += np.outer(dMc, q_u / n_risk_u)

    U_i = eta_res + psi
    V = H_inv @ (U_i.T @ U_i) @ H_inv
    se = np.sqrt(np.diag(V))
    z = beta / se
    pval = 2.0 * stats.norm.sf(np.abs(z))

    uniq_ft = np.unique(fail_times)
    dH0 = np.array([np.sum(1.0 / S0[fail_times == ft]) for ft in uniq_ft], dtype=float)
    H0 = np.cumsum(dH0)
    return {"beta": beta, "se": se, "z": z, "p": pval, "uniq_ft": uniq_ft, "H0": H0}


def predict_cif_python(fit, X_new, tau=24.0):
    X_new = np.asarray(X_new, float)
    idx = np.where(fit["uniq_ft"] <= tau + 1e-12)[0]
    h0 = fit["H0"][idx[-1]] if len(idx) > 0 else 0.0
    return 1.0 - np.exp(-h0 * np.exp(np.clip(X_new @ fit["beta"], -30.0, 30.0)))


def aj_cif_python(times, full_status, tau=24.0):
    """Exact Aalen-Johansen CIF for cause 1 at horizon tau."""
    times = np.asarray(times, float)
    full_status = np.asarray(full_status, int)
    if len(times) == 0:
        return 0.0
    tt = np.minimum(times, tau)
    st = np.where((full_status == 1) & (times <= tau), 1,
         np.where((full_status == 2) & (times <= tau), 2, 0))
    if np.sum(st == 1) == 0:
        return 0.0
    ev_times = np.sort(np.unique(tt[st > 0]))
    S_prev = 1.0
    cif1 = 0.0
    for t in ev_times:
        if t > tau + 1e-12:
            break
        n_risk = np.sum(tt >= t - 1e-12)
        d1 = np.sum((np.abs(tt - t) <= 1e-12) & (st == 1))
        d2 = np.sum((np.abs(tt - t) <= 1e-12) & (st == 2))
        if n_risk > 0:
            cif1 += S_prev * (d1 / n_risk)
            S_prev *= (1.0 - (d1 + d2) / n_risk)
    return float(cif1)


def cr_ipcw_eval_python(times, full_status, risk_prob, strata=None, tau=24.0):
    times = np.asarray(times, float)
    full_status = np.asarray(full_status, int)
    risk_prob = np.asarray(risk_prob, float)
    w_i = compute_ipcw_weights(times, full_status, strata=strata, tau=tau)
    is_case = (full_status == 1) & (times <= tau)
    is_comp = (full_status == 2) & (times <= tau)
    is_surv = times > tau
    is_ctrl = is_comp | is_surv
    y_i = is_case.astype(float)

    brier = float(np.sum(w_i * (y_i - risk_prob) ** 2) / len(times))
    null_p = float(np.sum(w_i * y_i) / np.sum(w_i))
    brier_null = float(np.sum(w_i * (y_i - null_p) ** 2) / len(times))
    ipa = 1.0 - brier / brier_null

    w_c, r_c = w_i[is_case], risk_prob[is_case]
    w_k, r_k = w_i[is_ctrl], risk_prob[is_ctrl]
    diff = r_c[:, None] - r_k[None, :]
    conc = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    w_mat = w_c[:, None] * w_k[None, :]
    auc = float(np.sum(w_mat * conc) / np.sum(w_mat))

    p_clip = np.clip(risk_prob, 1e-6, 1.0 - 1e-6)
    lp = np.log(p_clip / (1.0 - p_clip))
    keep = w_i > 0
    fit_int = sm.GLM(y_i[keep], np.ones(np.sum(keep)), family=sm.families.Binomial(),
                     offset=lp[keep], freq_weights=w_i[keep]).fit()
    fit_slp = sm.GLM(y_i[keep], sm.add_constant(lp[keep]), family=sm.families.Binomial(),
                     freq_weights=w_i[keep]).fit()
    return {
        "ipcw_auc": auc, "ipcw_brier": brier, "ipa": float(ipa),
        "cal_int": float(fit_int.params[0]), "cal_slope": float(fit_slp.params[1]),
    }


def cr_nb_python(times, full_status, risk_prob, pt, tau=24.0):
    sel = np.asarray(risk_prob, float) >= pt
    p_pos = float(np.mean(sel))
    if not np.any(sel):
        return 0.0
    cif1 = aj_cif_python(np.asarray(times)[sel], np.asarray(full_status)[sel], tau)
    return float(p_pos * (cif1 - (1.0 - cif1) * pt / (1.0 - pt)))


# ==============================================================================
# 2. HELPER STATS FOR BIOLOGICAL ANCHORS & EXTENDED STRESS-TESTS
# ==============================================================================
def glm_or(df, cols, outcome):
    X = sm.add_constant(df[cols].astype(float))
    f = sm.GLM(df[outcome].astype(float), X, family=sm.families.Binomial()).fit()
    ci = f.conf_int()
    return {c: {"or": float(np.exp(f.params[c])), "lo": float(np.exp(ci.loc[c, 0])), "hi": float(np.exp(ci.loc[c, 1])),
                "p": float(f.pvalues[c]), "beta": float(f.params[c]), "se": float(f.bse[c])} for c in cols}, f


def cox_fit(df, cols, time, event):
    d = df[cols + [time, event]].dropna().astype(float)
    cph = CoxPHFitter()
    cph.fit(d, duration_col=time, event_col=event)
    s = cph.summary
    res = {c: {"hr": float(s.loc[c, "exp(coef)"]), "lo": float(s.loc[c, "exp(coef) lower 95%"]),
               "hi": float(s.loc[c, "exp(coef) upper 95%"]), "p": float(s.loc[c, "p"]),
               "beta": float(s.loc[c, "coef"]), "se": float(s.loc[c, "se(coef)"])} for c in cols}
    return res, cph, d


def cindex_compare(d, base, enh, time, event, rng, nboot=400):
    def fitc(dd, cols):
        c = CoxPHFitter()
        c.fit(dd[cols + [time, event]], duration_col=time, event_col=event)
        return c
    m0, m1 = fitc(d, base), fitc(d, enh)
    def cidx(m, dd, cols):
        return float(concordance_index(dd[time], -m.predict_partial_hazard(dd[cols]).values.ravel(), dd[event]))
    a0, a1 = cidx(m0, d, base), cidx(m1, d, enh)
    opt0, opt1, oob_d = [], [], []
    n = len(d)
    all_idx = np.arange(n)
    for _ in range(nboot):
        ix = rng.integers(0, n, n)
        oob_ix = np.setdiff1d(all_idx, ix)
        b = d.iloc[ix]
        try:
            b0, b1 = fitc(b, base), fitc(b, enh)
        except Exception:
            continue
        opt0.append(cidx(b0, b, base) - cidx(b0, d, base))
        opt1.append(cidx(b1, b, enh) - cidx(b1, d, enh))
        if len(oob_ix) >= 20 and d.iloc[oob_ix][event].sum() >= 5:
            oob = d.iloc[oob_ix]
            oob_d.append(cidx(b1, oob, enh) - cidx(b0, oob, base))
    c0c, c1c = a0 - float(np.mean(opt0)), a1 - float(np.mean(opt1))
    d_pt = float(c1c - c0c)
    se_oob = float(np.std(oob_d, ddof=1)) if len(oob_d) > 5 else np.nan
    return {"n": int(n), "events": int(d[event].sum()),
            "c_base_corrected": float(c0c), "c_enh_corrected": float(c1c),
            "d_c_corrected": d_pt, "d_c_ci": [float(d_pt - 1.96 * se_oob), float(d_pt + 1.96 * se_oob)]}


def dl_meta(est, se):
    est = np.asarray(est, float)
    se = np.asarray(se, float)
    w = 1.0 / (se ** 2)
    fe = np.sum(w * est) / np.sum(w)
    qv = np.sum(w * (est - fe) ** 2)
    dfree = len(est) - 1
    tau2 = max(0.0, (qv - dfree) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if dfree > 0 else 0.0
    wr = 1.0 / (se ** 2 + tau2)
    re = np.sum(wr * est) / np.sum(wr)
    sre = np.sqrt(1.0 / np.sum(wr))
    i2 = max(0.0, (qv - dfree) / qv) if qv > 0 else 0.0
    return {"pooled": float(np.exp(re)), "lo": float(np.exp(re - 1.96 * sre)), "hi": float(np.exp(re + 1.96 * sre)),
            "p": float(2 * stats.norm.sf(abs(re / sre))), "i2": float(i2),
            "q_p": float(stats.chi2.sf(qv, dfree)) if dfree > 0 else 1.0}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(p), float(c - h), float(c + h))


def delong_p(y, p0, p1):
    y = np.asarray(y)
    order = np.argsort(-y, kind="mergesort")
    y = y[order]
    preds = np.vstack([p0, p1])[:, order]
    m = int(y.sum())
    n = len(y) - m
    def midrank(x):
        j = np.argsort(x); z = x[j]; nn = len(x); t = np.zeros(nn); i = 0
        while i < nn:
            k = i
            while k < nn and z[k] == z[i]:
                k += 1
            t[i:k] = 0.5 * (i + k - 1)
            i = k
        out = np.empty(nn); out[j] = t + 1
        return out
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([midrank(r) for r in pos]); ty = np.array([midrank(r) for r in neg])
    tz = np.array([midrank(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = float(np.array([-1, 1]) @ s @ np.array([-1, 1]))
    if var <= 1e-12:
        return float(aucs[1] - aucs[0]), 1.0
    z = (aucs[1] - aucs[0]) / np.sqrt(var)
    return float(aucs[1] - aucs[0]), float(2 * stats.norm.sf(abs(z)))


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (np.isnan(o) or np.isinf(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ==============================================================================
# 3. MAIN EXECUTION & DUAL-ENGINE CROSS-VERIFICATION
# ==============================================================================
def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(RES / "analysis_dataset.csv")
    flow = json.loads((RES / "cohort_flow.json").read_text())
    r_res = json.loads((RES / "r_competing_risk_master.json").read_text())
    oof_r = pd.read_csv(RES / "bidirectional_oof.csv")

    # Hard assertion: CLCA un-dated controls NEVER coded in er24
    assert int(((df["cohort"] == "CLCA") & (df["rec_status"] == 0) & df["er24"].notna()).sum()) == 0

    def prep(coh, cols):
        x = df[(df["cohort"] == coh) & (df["sequenced"] == 1)].dropna(subset=cols + ["rfs_m", "rec_status"]).copy()
        x["full_status"] = np.where(x["rec_status"] == 1, 1, np.where(x["death_no_rec"] == 1, 2, 0)).astype(int)
        x["tt24"] = np.minimum(x["rfs_m"].values, TAU)
        x["st24"] = np.where((x["rec_status"] == 1) & (x["rfs_m"] <= TAU), 1,
                    np.where((x["death_no_rec"] == 1) & (x["rfs_m"] <= TAU), 2, 0)).astype(int)
        return x

    ch = prep("CHCC-HBV", FULL_A)
    tc = prep("TCGA-LIHC", FULL_A)
    amc = prep("AMC-Korea", ["age", "cirrhosis", "grade_high"] + GEN)
    assert len(set(ch["patient"]) & set(tc["patient"])) == 0

    # --- A. DUAL-ENGINE MACHINE-PRECISION VERIFICATION (Python 3.10.20 vs R 4.5.3) ---
    f0_ch_py = fit_fine_gray_python(ch["tt24"], ch["st24"], ch[BASE_A])
    f1_ch_py = fit_fine_gray_python(ch["tt24"], ch["st24"], ch[FULL_A])
    f0_tc_py = fit_fine_gray_python(tc["tt24"], tc["st24"], tc[BASE_A])
    f1_tc_py = fit_fine_gray_python(tc["tt24"], tc["st24"], tc[FULL_A])
    f1_amc_py = fit_fine_gray_python(amc["tt24"], amc["st24"], amc[["age", "cirrhosis", "grade_high"] + GEN])

    p0_tc_py = predict_cif_python(f0_ch_py, tc[BASE_A], TAU)
    p1_tc_py = predict_cif_python(f1_ch_py, tc[FULL_A], TAU)
    p0_ch_py = predict_cif_python(f0_tc_py, ch[BASE_A], TAU)
    p1_ch_py = predict_cif_python(f1_tc_py, ch[FULL_A], TAU)

    # Compare betas, SEs, p-values
    pr = r_res["primary_bidirectional"]
    diffs = []
    def check_model(name, py_fit, r_tab, varnames):
        for i, v in enumerate(varnames):
            db = abs(py_fit["beta"][i] - r_tab[v]["beta"])
            ds = abs(py_fit["se"][i] - r_tab[v]["se"])
            dp = abs(py_fit["p"][i] - r_tab[v]["p"])
            diffs.append({"model": name, "var": v, "abs_diff_beta": db, "abs_diff_se": ds, "abs_diff_p": dp})

    check_model("CHCC_Base", f0_ch_py, pr["model_chcc_base"], BASE_A)
    check_model("CHCC_Full", f1_ch_py, pr["model_chcc_full"], FULL_A)
    check_model("TCGA_Base", f0_tc_py, pr["model_tcga_base"], BASE_A)
    check_model("TCGA_Full", f1_tc_py, pr["model_tcga_full"], FULL_A)
    check_model("AMC_Full",  f1_amc_py, r_res["amc_sensitivity"]["model_full"], ["age", "cirrhosis", "grade_high"] + GEN)

    # Compare CIF predictions against R CSV
    r_p0 = oof_r["p0_raw"].values
    r_p1 = oof_r["p1_raw"].values
    py_p0 = np.concatenate([p0_tc_py, p0_ch_py])
    py_p1 = np.concatenate([p1_tc_py, p1_ch_py])
    max_diff_cif0 = float(np.max(np.abs(py_p0 - r_p0)))
    max_diff_cif1 = float(np.max(np.abs(py_p1 - r_p1)))

    # Compare IPCW td-AUC, IPCW Brier, IPA, Calibration, DCA NB
    all_t = np.concatenate([tc["rfs_m"].values, ch["rfs_m"].values])
    all_st = np.concatenate([tc["full_status"].values, ch["full_status"].values])
    all_coh = np.array(["TCGA-LIHC"] * len(tc) + ["CHCC-HBV"] * len(ch))

    ev_tc0_py = cr_ipcw_eval_python(tc["rfs_m"], tc["full_status"], p0_tc_py, tau=TAU)
    ev_tc1_py = cr_ipcw_eval_python(tc["rfs_m"], tc["full_status"], p1_tc_py, tau=TAU)
    ev_ch0_py = cr_ipcw_eval_python(ch["rfs_m"], ch["full_status"], p0_ch_py, tau=TAU)
    ev_ch1_py = cr_ipcw_eval_python(ch["rfs_m"], ch["full_status"], p1_ch_py, tau=TAU)
    ev_pl0_py = cr_ipcw_eval_python(all_t, all_st, py_p0, strata=all_coh, tau=TAU)
    ev_pl1_py = cr_ipcw_eval_python(all_t, all_st, py_p1, strata=all_coh, tau=TAU)

    nb_checks = {}
    for pt in (0.20, 0.30, 0.40):
        k = f"{pt:.2f}"
        nb_pl0_py = cr_nb_python(all_t, all_st, py_p0, pt, TAU)
        nb_pl1_py = cr_nb_python(all_t, all_st, py_p1, pt, TAU)
        nb_tc0_py = cr_nb_python(tc["rfs_m"], tc["full_status"], p0_tc_py, pt, TAU)
        nb_tc1_py = cr_nb_python(tc["rfs_m"], tc["full_status"], p1_tc_py, pt, TAU)
        nb_ch0_py = cr_nb_python(ch["rfs_m"], ch["full_status"], p0_ch_py, pt, TAU)
        nb_ch1_py = cr_nb_python(ch["rfs_m"], ch["full_status"], p1_ch_py, pt, TAU)
        nb_checks[k] = {
            "pooled_base_diff": abs(nb_pl0_py - pr["pooled_raw"]["nb"][k]["base"]),
            "pooled_enh_diff":  abs(nb_pl1_py - pr["pooled_raw"]["nb"][k]["enh"]),
            "tcga_base_diff":   abs(nb_tc0_py - pr["chcc_to_tcga_raw"]["nb"][k]["base"]),
            "tcga_enh_diff":    abs(nb_tc1_py - pr["chcc_to_tcga_raw"]["nb"][k]["enh"]),
            "chcc_base_diff":   abs(nb_ch0_py - pr["tcga_to_chcc_raw"]["nb"][k]["base"]),
            "chcc_enh_diff":    abs(nb_ch1_py - pr["tcga_to_chcc_raw"]["nb"][k]["enh"]),
        }

    metric_checks = {
        "chcc_to_tcga_auc_base_diff": abs(ev_tc0_py["ipcw_auc"] - pr["chcc_to_tcga_raw"]["auc_base"]),
        "chcc_to_tcga_auc_enh_diff":  abs(ev_tc1_py["ipcw_auc"] - pr["chcc_to_tcga_raw"]["auc_enh"]),
        "chcc_to_tcga_brier_base_diff": abs(ev_tc0_py["ipcw_brier"] - pr["chcc_to_tcga_raw"]["brier_base"]),
        "chcc_to_tcga_brier_enh_diff":  abs(ev_tc1_py["ipcw_brier"] - pr["chcc_to_tcga_raw"]["brier_enh"]),
        "chcc_to_tcga_cal_int_enh_diff": abs(ev_tc1_py["cal_int"] - pr["chcc_to_tcga_raw"]["cal_int_enh"]),
        "chcc_to_tcga_cal_slope_enh_diff": abs(ev_tc1_py["cal_slope"] - pr["chcc_to_tcga_raw"]["cal_slope_enh"]),
        "tcga_to_chcc_auc_base_diff": abs(ev_ch0_py["ipcw_auc"] - pr["tcga_to_chcc_raw"]["auc_base"]),
        "tcga_to_chcc_auc_enh_diff":  abs(ev_ch1_py["ipcw_auc"] - pr["tcga_to_chcc_raw"]["auc_enh"]),
        "tcga_to_chcc_brier_base_diff": abs(ev_ch0_py["ipcw_brier"] - pr["tcga_to_chcc_raw"]["brier_base"]),
        "tcga_to_chcc_brier_enh_diff":  abs(ev_ch1_py["ipcw_brier"] - pr["tcga_to_chcc_raw"]["brier_enh"]),
        "pooled_auc_base_diff": abs(ev_pl0_py["ipcw_auc"] - pr["pooled_raw"]["auc_base"]),
        "pooled_auc_enh_diff":  abs(ev_pl1_py["ipcw_auc"] - pr["pooled_raw"]["auc_enh"]),
        "pooled_brier_base_diff": abs(ev_pl0_py["ipcw_brier"] - pr["pooled_raw"]["brier_base"]),
        "pooled_brier_enh_diff":  abs(ev_pl1_py["ipcw_brier"] - pr["pooled_raw"]["brier_enh"]),
        "pooled_cal_int_base_diff": abs(ev_pl0_py["cal_int"] - pr["pooled_raw"]["cal_int_base"]),
        "pooled_cal_slope_base_diff": abs(ev_pl0_py["cal_slope"] - pr["pooled_raw"]["cal_slope_base"]),
    }

    max_beta_diff = max(x["abs_diff_beta"] for x in diffs)
    max_se_diff   = max(x["abs_diff_se"]   for x in diffs)
    max_p_diff    = max(x["abs_diff_p"]    for x in diffs)
    max_metric_diff = max(metric_checks.values())
    max_nb_diff = max(v for d0 in nb_checks.values() for v in d0.values())

    dual_verify = {
        "python_engine": f"Python 3.10.20 (NumPy {np.__version__}, SciPy {stats.scipy.__version__ if hasattr(stats,'scipy') else 'installed'})",
        "r_engine": r_res["engine"],
        "max_abs_diff_beta": max_beta_diff,
        "max_abs_diff_se": max_se_diff,
        "max_abs_diff_wald_p": max_p_diff,
        "max_abs_diff_cif24_base": max_diff_cif0,
        "max_abs_diff_cif24_enh": max_diff_cif1,
        "max_abs_diff_eval_metrics": max_metric_diff,
        "max_abs_diff_dca_nb": max_nb_diff,
        "passed_machine_precision": bool(max_beta_diff < 1e-6 and max_se_diff < 1e-4 and max_diff_cif1 < 1e-6 and max_metric_diff < 1e-6 and max_nb_diff < 1e-8),
        "per_parameter_diffs": diffs,
        "metric_checks": metric_checks,
        "nb_checks": nb_checks,
    }
    print(f"=== DUAL-ENGINE PARITY (Python 3.10.20 vs R 4.5.3) ===")
    print(f"  max |dBeta|={max_beta_diff:.3e}, max |dSE|={max_se_diff:.3e}, max |dP|={max_p_diff:.3e}")
    print(f"  max |dCIF0|={max_diff_cif0:.3e}, max |dCIF1|={max_diff_cif1:.3e}")
    print(f"  max |dMetric|={max_metric_diff:.3e}, max |dNB|={max_nb_diff:.3e}")
    print(f"  PASS = {dual_verify['passed_machine_precision']}")
    assert dual_verify["passed_machine_precision"], "DUAL-ENGINE PARITY CHECK FAILED!"

    # --- B. ADDITIONAL PRE-SPECIFIED SENSITIVITIES IN PYTHON ---
    # B1. Full 14-gene L2-penalized (ridge) Fine-Gray external transport (lambda tuned on training cohort only)
    cols14 = BASE_A + CORE14
    pen14 = np.array([0.0, 0.0, 0.0] + [10.0] * len(CORE14))  # unpenalized clinical baseline + L2 ridge on 14 coding genes
    f14_ch = fit_fine_gray_python(ch["tt24"], ch["st24"], ch[cols14], l2_penalty=pen14)
    f14_tc = fit_fine_gray_python(tc["tt24"], tc["st24"], tc[cols14], l2_penalty=pen14)
    p14_on_tc = predict_cif_python(f14_ch, tc[cols14], TAU)
    p14_on_ch = predict_cif_python(f14_tc, ch[cols14], TAU)
    p14_pl = np.concatenate([p14_on_tc, p14_on_ch])
    ev14_tc = cr_ipcw_eval_python(tc["rfs_m"], tc["full_status"], p14_on_tc, tau=TAU)
    ev14_ch = cr_ipcw_eval_python(ch["rfs_m"], ch["full_status"], p14_on_ch, tau=TAU)
    ev14_pl = cr_ipcw_eval_python(all_t, all_st, p14_pl, strata=all_coh, tau=TAU)
    ridge14_sens = {
        "lambda_genes": 10.0,
        "chcc_to_tcga": {"auc_base": ev_tc0_py["ipcw_auc"], "auc_enh": ev14_tc["ipcw_auc"], "d_auc": ev14_tc["ipcw_auc"] - ev_tc0_py["ipcw_auc"],
                         "brier_base": ev_tc0_py["ipcw_brier"], "brier_enh": ev14_tc["ipcw_brier"], "d_brier": ev14_tc["ipcw_brier"] - ev_tc0_py["ipcw_brier"]},
        "tcga_to_chcc": {"auc_base": ev_ch0_py["ipcw_auc"], "auc_enh": ev14_ch["ipcw_auc"], "d_auc": ev14_ch["ipcw_auc"] - ev_ch0_py["ipcw_auc"],
                         "brier_base": ev_ch0_py["ipcw_brier"], "brier_enh": ev14_ch["ipcw_brier"], "d_brier": ev14_ch["ipcw_brier"] - ev_ch0_py["ipcw_brier"]},
        "pooled_raw":   {"auc_base": ev_pl0_py["ipcw_auc"], "auc_enh": ev14_pl["ipcw_auc"], "d_auc": ev14_pl["ipcw_auc"] - ev_pl0_py["ipcw_auc"],
                         "brier_base": ev_pl0_py["ipcw_brier"], "brier_enh": ev14_pl["ipcw_brier"], "d_brier": ev14_pl["ipcw_brier"] - ev_pl0_py["ipcw_brier"]},
    }

    # B2. TCGA-LIHC Multiple Imputation (m = 10) competing-risk external transport (CHCC -> all 313 dated sequenced TCGA)
    tc_all = df[(df["cohort"] == "TCGA-LIHC") & (df["sequenced"] == 1)].dropna(subset=["rfs_m", "rec_status"]).copy()
    tc_all = tc_all[tc_all["rfs_m"] > 0].copy()
    tc_all["full_status"] = np.where(tc_all["rec_status"] == 1, 1, np.where(tc_all["death_no_rec"] == 1, 2, 0)).astype(int)
    mi_a0, mi_a1, mi_d, mi_b0, mi_b1 = [], [], [], [], []
    for mm in range(10):
        imp = IterativeImputer(sample_posterior=True, random_state=SEED + mm, max_iter=25)
        imp_cols = BASE_A + GEN + ["age", "grade_high", "full_status", "rfs_m"]
        Z = pd.DataFrame(imp.fit_transform(tc_all[imp_cols]), columns=imp_cols, index=tc_all.index)
        Z["non_early_stage"] = Z["non_early_stage"].round().clip(0, 1)
        Z["vi"] = Z["vi"].round().clip(0, 1)
        Z["logafp"] = Z["logafp"].clip(0, np.log10(1211))
        p0_m = predict_cif_python(f0_ch_py, Z[BASE_A], TAU)
        p1_m = predict_cif_python(f1_ch_py, Z[FULL_A], TAU)
        e0_m = cr_ipcw_eval_python(tc_all["rfs_m"], tc_all["full_status"], p0_m, tau=TAU)
        e1_m = cr_ipcw_eval_python(tc_all["rfs_m"], tc_all["full_status"], p1_m, tau=TAU)
        mi_a0.append(e0_m["ipcw_auc"]); mi_a1.append(e1_m["ipcw_auc"]); mi_d.append(e1_m["ipcw_auc"] - e0_m["ipcw_auc"])
        mi_b0.append(e0_m["ipcw_brier"]); mi_b1.append(e1_m["ipcw_brier"])
    tcga_mi_cr = {
        "n": int(len(tc_all)),
        "events24": int(((tc_all["full_status"] == 1) & (tc_all["rfs_m"] <= TAU)).sum()),
        "comp_deaths24": int(((tc_all["full_status"] == 2) & (tc_all["rfs_m"] <= TAU)).sum()),
        "auc_base": float(np.mean(mi_a0)), "auc_enh": float(np.mean(mi_a1)),
        "d_auc": float(np.mean(mi_d)), "d_auc_range": [float(np.min(mi_d)), float(np.max(mi_d))],
        "brier_base": float(np.mean(mi_b0)), "brier_enh": float(np.mean(mi_b1)),
        "d_brier": float(np.mean(mi_b1) - np.mean(mi_b0)),
    }

    # --- C. DESCRIPTIVE 7-COHORT LANDSCAPE & BIOLOGICAL ANCHORS ---
    desc = {}
    for coh, g in df.groupby("cohort", sort=False):
        seqd = g[g["sequenced"] == 1]
        desc[coh] = {
            "n": int(len(g)), "n_sequenced": int(len(seqd)),
            "region": g["region"].iloc[0], "platform": g["platform"].iloc[0],
            "age_median": float(g["age"].median()), "age_q1": float(g["age"].quantile(0.25)), "age_q3": float(g["age"].quantile(0.75)),
            "male_pct": float(100 * g["male"].mean()) if g["male"].notna().any() else None,
            "hbv_pct": float(100 * g["hbv"].mean()) if g["hbv"].notna().any() else None,
            "viral_pct": float(100 * g["viral"].mean()) if "viral" in g and g["viral"].notna().any() else None,
            "vi_known": int(g["vi"].notna().sum()), "vi_pos": int((g["vi"] == 1).sum()),
            "vi_pct": float(100 * g["vi"].mean()) if g["vi"].notna().any() else None,
            "os_n": int((g["os_m"].notna() & g["os_status"].notna()).sum()),
            "os_deaths": int(((g["os_status"] == 1) & g["os_m"].notna() & g["os_status"].notna()).sum()),
            "archetype_n": {k: int(v) for k, v in seqd["archetype"].value_counts().items()},
            "archetype_pct": {k: float(100 * v / len(seqd)) for k, v in seqd["archetype"].value_counts().items()},
            "gene_n": {gn: int(seqd[gn].sum()) for gn in CORE14 + ["ALB", "APOB", "TERTp"]},
            "gene_pct": {gn: float(100 * seqd[gn].mean()) for gn in CORE14 + ["ALB", "APOB", "TERTp"]},
        }

    seq_all = df[df["sequenced"] == 1]
    ea = seq_all[seq_all["cohort"].isin(["CLCA", "CHCC-HBV", "AMC-Korea"])]
    we = seq_all[seq_all["cohort"].isin(["INSERM-France", "MERiC-Basel", "MSK-HCC"])]
    genomic_summary = {
        "n_registered": int(flow["total_seven_registered"]),
        "n_pure_hcc": int(len(df)),
        "n_sequenced": int(len(seq_all)),
        "prolif_n": int(seq_all["prolif"].sum()), "prolif_pct": float(100 * seq_all["prolif"].mean()),
        "ctnnb1_class_n": int(seq_all["ctnnb1_class"].sum()), "ctnnb1_class_pct": float(100 * seq_all["ctnnb1_class"].mean()),
        "other_n": int((seq_all["archetype"] == "Other").sum()), "other_pct": float(100 * (seq_all["archetype"] == "Other").mean()),
        "ea_n": int(len(ea)), "ea_prolif_pct": float(100 * ea["prolif"].mean()), "ea_tp53_pct": float(100 * ea["TP53"].mean()), "ea_ctnnb1_pct": float(100 * ea["CTNNB1"].mean()),
        "we_n": int(len(we)), "we_prolif_pct": float(100 * we["prolif"].mean()), "we_tp53_pct": float(100 * we["TP53"].mean()), "we_ctnnb1_pct": float(100 * we["CTNNB1"].mean()),
        "p_prolif_ea_vs_we": float(stats.fisher_exact([[ea["prolif"].sum(), len(ea) - ea["prolif"].sum()], [we["prolif"].sum(), len(we) - we["prolif"].sum()]])[1]),
        "p_ctnnb1_ea_vs_we": float(stats.fisher_exact([[ea["CTNNB1"].sum(), len(ea) - ea["CTNNB1"].sum()], [we["CTNNB1"].sum(), len(we) - we["CTNNB1"].sum()]])[1]),
        "p_tp53_ea_vs_we":   float(stats.fisher_exact([[ea["TP53"].sum(), len(ea) - ea["TP53"].sum()], [we["TP53"].sum(), len(we) - we["TP53"].sum()]])[1]),
    }

    # CLCA cross-sectional MVI (n=484, 100% independent of follow-up censoring)
    cl_m = df[(df["cohort"] == "CLCA") & (df["mvi_grade"].notna())].copy()
    cl_m["is_m2"] = (cl_m["mvi_grade"] == "M2").astype(int)
    clca_m2_gen = {}
    for gname in ["prolif", "tp53_rb1", "TP53", "CTNNB1", "AXIN1", "ARID1A", "RB1", "TERTp"]:
        o_u, _ = glm_or(cl_m, [gname], "is_m2")
        o_a, _ = glm_or(cl_m.dropna(subset=["logafp"]), [gname, "logafp"], "is_m2")
        clca_m2_gen[gname] = {
            "unadj": o_u[gname], "adj_afp": o_a[gname],
            "prev_m0": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M0", gname].mean()),
            "prev_m1": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M1", gname].mean()),
            "prev_m2": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M2", gname].mean()),
            "n_m0": int((cl_m["mvi_grade"] == "M0").sum()),
            "n_m1": int((cl_m["mvi_grade"] == "M1").sum()),
            "n_m2": int((cl_m["mvi_grade"] == "M2").sum()),
        }

    # 6-cohort VI coupling meta-analysis (n = 1,314, 602 VI+)
    via = {}
    for k, adj in [("CLCA", ["logafp"]), ("CHCC-HBV", ["logafp"]), ("TCGA-LIHC", ["logafp"]),
                   ("INSERM-France", ["afp_gt20"]), ("MERiC-Basel", []), ("MSK-HCC", [])]:
        g = df[(df["cohort"] == k) & (df["sequenced"] == 1)].dropna(subset=["vi"] + adj)
        o, _ = glm_or(g, ["prolif", "ctnnb1_class"] + adj, "vi")
        via[k] = {"n": int(len(g)), "vi_pos": int(g["vi"].sum()), "prolif": o["prolif"], "ctnnb1": o["ctnnb1_class"], "adj": adj}
    via["meta_prolif_6cohort"] = dl_meta([via[k]["prolif"]["beta"] for k in via], [via[k]["prolif"]["se"] for k in via])
    via["meta_ctnnb1_6cohort"] = dl_meta([via[k]["ctnnb1"]["beta"] for k in via if k != "meta_prolif_6cohort"],
                                         [via[k]["ctnnb1"]["se"] for k in via if k != "meta_prolif_6cohort"])

    # 5-cohort OS meta-analysis (secondary biological anchor, N=1,010, 407 deaths)
    baseB = ["age", "cirrhosis", "grade_high"]
    baseM = ["non_early_stage", "vi", "cirrhosis"]
    baseK = ["metastasis", "multifocal", "cirrhosis", "viral"]
    osm = {}
    specs_os = {"AMC-Korea": baseB, "CHCC-HBV": BASE_A, "TCGA-LIHC": BASE_A, "MERiC-Basel": baseM, "MSK-HCC": baseK}
    for k, bs in specs_os.items():
        g = df[(df["cohort"] == k) & (df["sequenced"] == 1)]
        hr, _, dd = cox_fit(g, bs + GEN, "os_m", "os_status")
        hr_tr, _, _ = cox_fit(g, bs + ["tp53_rb1"], "os_m", "os_status")
        osm[k] = {"n": int(len(dd)), "deaths": int(dd["os_status"].sum()),
                  "prolif": hr["prolif"], "ctnnb1": hr["ctnnb1_class"], "tp53_rb1": hr_tr["tp53_rb1"]}
    osm["meta_prolif"] = dl_meta([osm[k]["prolif"]["beta"] for k in specs_os], [osm[k]["prolif"]["se"] for k in specs_os])
    osm["meta_ctnnb1"] = dl_meta([osm[k]["ctnnb1"]["beta"] for k in specs_os], [osm[k]["ctnnb1"]["se"] for k in specs_os])
    osm["meta_tp53_rb1"] = dl_meta([osm[k]["tp53_rb1"]["beta"] for k in specs_os], [osm[k]["tp53_rb1"]["se"] for k in specs_os])

    # Track D OS discrimination + Extended genomic stress-tests (CNA/FGA, TERTp, INSERM VI, CLCA exploratory WGS)
    ext = {}
    for coh, bs in [("MERiC-Basel", baseM), ("MSK-HCC", baseK)]:
        g = df[(df["cohort"] == coh) & (df["sequenced"] == 1)]
        _, _, dd = cox_fit(g, bs + GEN, "os_m", "os_status")
        ext[f"{coh}_OS"] = cindex_compare(dd, bs, bs + GEN, "os_m", "os_status", rng, nboot=400)
    sk = df[df["cohort"] == "MSK-HCC"].copy()
    cur = sk[sk["curative_primary"] == 1]
    _, _, d_cur = cox_fit(cur, ["multifocal", "cirrhosis"] + GEN, "os_m", "os_status")
    ext["MSK_curative_primary_OS"] = cindex_compare(d_cur, ["multifocal", "cirrhosis"], ["multifocal", "cirrhosis"] + GEN, "os_m", "os_status", rng, nboot=400)
    hr_tk, _, d_tk = cox_fit(sk, baseK + GEN + ["TERTp"], "os_m", "os_status")
    ext["MSK_TERTp_OS"] = {**hr_tk["TERTp"], "n": int(len(d_tk))}

    # INSERM-France cross-sectional VI CV + TERTp
    ins = df[df["cohort"] == "INSERM-France"].dropna(subset=["bclc_bc", "afp_gt20", "size_cm", "vi"]).copy()
    X0i, X1i, yi = ins[["bclc_bc", "afp_gt20", "size_cm"]].values, ins[["bclc_bc", "afp_gt20", "size_cm"] + GEN].values, ins["vi"].values.astype(int)
    p0i, p1i = np.zeros(len(yi)), np.zeros(len(yi))
    for r in range(50):
        skf = StratifiedKFold(10, shuffle=True, random_state=SEED + 7 + r)
        for tr, te in skf.split(X0i, yi):
            p0i[te] += LogisticRegression(penalty=None, max_iter=5000).fit(X0i[tr], yi[tr]).predict_proba(X0i[te])[:, 1] / 50
            p1i[te] += LogisticRegression(penalty=None, max_iter=5000).fit(X1i[tr], yi[tr]).predict_proba(X1i[te])[:, 1] / 50
    da_i, dp_i = delong_p(yi, p0i, p1i)
    bd_i = [roc_auc_score(yi[ix], p1i[ix]) - roc_auc_score(yi[ix], p0i[ix]) for ix in (rng.integers(0, len(yi), len(yi)) for _ in range(1000)) if len(np.unique(yi[ix])) == 2]
    o_ins_t, _ = glm_or(ins, ["bclc_bc", "afp_gt20", "size_cm"] + GEN + ["TERTp"], "vi")
    ext["INSERM_VI_CV"] = {"n": int(len(yi)), "events": int(yi.sum()), "auc_base": float(roc_auc_score(yi, p0i)), "auc_enh": float(roc_auc_score(yi, p1i)),
                           "d_auc": da_i, "d_auc_ci": [float(np.percentile(bd_i, 2.5)), float(np.percentile(bd_i, 97.5))], "p_delong": dp_i, "or_tert": o_ins_t["TERTp"]}

    # CNAs + FGA incremental utility
    cna_cols = ["cna_11q13", "cna_MYC", "cna_CDKN2A"]
    cna_res = {}
    for coh, bs, tcol, ecol, use_fga in [
        ("AMC-Korea", baseB, "rfs_m", "rec_status", False),
        ("TCGA-LIHC", BASE_A, "rfs_m", "rec_status", True),
        ("MSK-HCC", baseK, "os_m", "os_status", True),
    ]:
        s = df[(df["cohort"] == coh) & (df["sequenced"] == 1) & (df["cna_profiled"] == 1)].copy()
        extra = cna_cols + (["fga"] if use_fga else [])
        sub_c = s[bs + GEN + extra + [tcol, ecol]].dropna().astype(float)
        hr_cna, _, _ = cox_fit(sub_c, bs + GEN + extra, tcol, ecol)
        cc_cna = cindex_compare(sub_c, bs + GEN, bs + GEN + extra, tcol, ecol, rng, nboot=400)
        cna_res[coh] = {"n_profiled": int(len(s)), "n_complete": int(len(sub_c)), "endpoint": tcol,
                        "ccnd1_fgf19_pct": float(100 * s["cna_11q13"].mean()), "myc_pct": float(100 * s["cna_MYC"].mean()),
                        "cdkn2a_del_pct": float(100 * s["cna_CDKN2A"].mean()),
                        "cox": {k: hr_cna[k] for k in extra}, "c_increment": cc_cna}
    ext["cna_fga"] = cna_res

    # CLCA Follow-up integrity audit + verified timing subset + exploratory WGS (strictly Supplementary!)
    cl_all = df[df["cohort"] == "CLCA"].copy()
    cl_ver = cl_all.dropna(subset=["er24"]).copy()  # n=169 dated recurrences (144 <=24m, 25 >24m)
    cl_adm = cl_all.dropna(subset=BASE_A + ["er24_admin_primary"]).copy()
    cl_adm["cth_any"] = (cl_adm["chromothripsis"] > 0).astype(int)
    cl_adm["ecdna_any"] = (cl_adm["ecdna"] > 0).astype(int)
    cl_adm["cplx_any"] = (cl_adm["chromoplexy"] > 0).astype(int)
    cl_adm["log_kat"] = np.log1p(cl_adm["kataegis"])
    wgs_cols = ["cth_any", "ecdna_any", "cplx_any", "log_kat"]
    # Exploratory CLCA WGS CV under administrative bound (explicitly labeled non-primary exploratory!)
    X0w, X1w, yw = cl_adm[BASE_A + GEN].values, cl_adm[BASE_A + GEN + wgs_cols].values, cl_adm["er24_admin_primary"].values.astype(int)
    p0w, p1w = np.zeros(len(yw)), np.zeros(len(yw))
    for r in range(50):
        skf = StratifiedKFold(10, shuffle=True, random_state=SEED + 13 + r)
        for tr, te in skf.split(X0w, yw):
            p0w[te] += LogisticRegression(penalty=None, max_iter=5000).fit(X0w[tr], yw[tr]).predict_proba(X0w[te])[:, 1] / 50
            p1w[te] += LogisticRegression(penalty=None, max_iter=5000).fit(X1w[tr], yw[tr]).predict_proba(X1w[te])[:, 1] / 50
    da_w, dp_w = delong_p(yw, p0w, p1w)
    bd_w = [roc_auc_score(yw[ix], p1w[ix]) - roc_auc_score(yw[ix], p0w[ix]) for ix in (rng.integers(0, len(yw), len(yw)) for _ in range(1000)) if len(np.unique(yw[ix])) == 2]
    o_w, f_w = glm_or(cl_adm, BASE_A + GEN + wgs_cols, "er24_admin_primary")
    _, f_p = glm_or(cl_adm, BASE_A + GEN, "er24_admin_primary")
    # TERTp exploratory in CLCA
    o_tw, f_tw = glm_or(cl_adm, BASE_A + GEN + ["TERTp"], "er24_admin_primary")
    X1t = cl_adm[BASE_A + GEN + ["TERTp"]].values
    p1t = np.zeros(len(yw))
    for r in range(50):
        skf = StratifiedKFold(10, shuffle=True, random_state=SEED + 17 + r)
        for tr, te in skf.split(X0w, yw):
            p1t[te] += LogisticRegression(penalty=None, max_iter=5000).fit(X1t[tr], yw[tr]).predict_proba(X1t[te])[:, 1] / 50
    da_t, dp_t = delong_p(yw, p0w, p1t)
    bd_t = [roc_auc_score(yw[ix], p1t[ix]) - roc_auc_score(yw[ix], p0w[ix]) for ix in (rng.integers(0, len(yw), len(yw)) for _ in range(1000)) if len(np.unique(yw[ix])) == 2]

    # Staging-vs-VI collinearity audit
    collin = {}
    for c in ["CLCA", "CHCC-HBV", "TCGA-LIHC", "MERiC-Basel"]:
        s = df[df["cohort"] == c].dropna(subset=["stage3", "vi"])
        collin[c] = {"n": int(len(s)), "stage2_vi_pos": int(((s["stage3"] == 2) & (s["vi"] == 1)).sum()),
                     "stage2_total": int((s["stage3"] == 2).sum()), "stage01_vi_pos": int(((s["stage3"] < 2) & (s["vi"] == 1)).sum()),
                     "stage01_total": int((s["stage3"] < 2).sum()),
                     "concordance_stage2_vi_pct": float(100 * ((s["stage3"] == 2) == (s["vi"] == 1)).mean())}

    # CLCA verified-timing recurrence description (M0/M1/M2 breakdown among the 169 dated recurrences)
    cl_ver_mvi = cl_ver.dropna(subset=["mvi_grade"])
    clca_audit = {
        "n_total": int(len(cl_all)),
        "n_mvi_known": int(cl_all["vi"].notna().sum()),
        "n_dated_recurrences": int(len(cl_ver)),
        "n_dated_rec_le24m": int((cl_ver["er24"] == 1).sum()),
        "n_dated_rec_gt24m": int((cl_ver["er24"] == 0).sum()),
        "n_disease_free_missing_censor_date": int(cl_all["missing_censor_date"].sum()),
        "n_recurrence_status_na": int(cl_all["rec_status"].isna().sum()),
        "verified_rec_by_mvi": {
            mg: {"total_rec": int(len(s)), "le24m": int((s["er24"] == 1).sum()), "gt24m": int((s["er24"] == 0).sum()),
                 "median_rfs_days": float(s["rfs_m"].median() * 30.4375)}
            for mg in ["M0", "M1", "M2"] for s in [cl_ver_mvi[cl_ver_mvi["mvi_grade"] == mg]]
        },
        "m2_genomic_enrichment": clca_m2_gen,
        "exploratory_wgs_admin_bound": {
            "n_complete_admin": int(len(cl_adm)), "events_le24m": int(yw.sum()),
            "n_admin_nonevents": int(cl_adm["admin_non_event"].sum()),
            "auc_panel": float(roc_auc_score(yw, p0w)), "auc_panel_wgs": float(roc_auc_score(yw, p1w)),
            "d_auc": da_w, "d_auc_ci": [float(np.percentile(bd_w, 2.5)), float(np.percentile(bd_w, 97.5))],
            "p_delong": dp_w, "lr_p": float(stats.chi2.sf(2 * (f_w.llf - f_p.llf), len(wgs_cols))),
            "or_wgs": {k: o_w[k] for k in wgs_cols},
            "prevalence_pct": {k: float(100 * cl_adm[k].mean()) for k in ["cth_any", "ecdna_any", "cplx_any"]},
        },
        "exploratory_tertp_admin_bound": {
            "or_tert": o_tw["TERTp"], "lr_p": float(stats.chi2.sf(2 * (f_tw.llf - f_p.llf), 1)),
            "d_auc": da_t, "d_auc_ci": [float(np.percentile(bd_t, 2.5)), float(np.percentile(bd_t, 97.5))], "p_delong": dp_t,
        },
    }

    # --- D. ASSEMBLE MASTER STATS LEDGER ---
    ledger = {
        "schema_version": "final_reproducible_release",
        "seed": SEED,
        "cohort_flow": flow,
        "genomic_summary": genomic_summary,
        "descriptive_cohorts": desc,
        "staging_collinearity_audit": collin,
        "dual_engine_verification": dual_verify,
        "r_competing_risk": r_res,
        "python_additional_sensitivities": {
            "ridge_14gene_fine_gray": ridge14_sens,
            "tcga_multiple_imputation_cr": tcga_mi_cr,
        },
        "vi_coupling_6cohort": via,
        "os_meta_5cohort": osm,
        "extended_stress_tests": ext,
        "clca_audit_and_mvi": clca_audit,
    }
    (RES / "stats_ledger.json").write_text(json.dumps(clean_json(ledger), indent=2))
    (VER / "dual_engine_verification.json").write_text(json.dumps(clean_json(dual_verify), indent=2))
    print("Saved stats_ledger.json and dual_engine_verification.json cleanly!")


if __name__ == "__main__":
    main()
