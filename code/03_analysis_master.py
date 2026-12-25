#!/usr/bin/env python3
"""Stage 1c - Master analysis engine for Article 14 (H03).

Deterministic (seed 20261211) computation of every statistical result across the 7 trans-continental HCC cohorts:
  1. Descriptive cohort matrix, staging-collinearity audit, and 14-gene core coding-exon + TERTp landscape.
  2. Track A non-collinear harmonized IECV (non_early_stage + VI + log10[AFP+1]) with raw transport AND
     domain intercept recalibration, DeLong AUC, calibration slope/intercept, Brier, NRI, IDI, and DCA.
  3. Continuous-time competing-risk validation (R Fine-Gray + Aalen-Johansen CIF + Python IPCW 24-month AUC,
     IPCW Brier, and Uno's C-index) across CHCC-HBV, TCGA-LIHC, and AMC-Korea (no <24m censoring exclusion).
  4. Occult high-risk M0 reclassification (M0 proliferative vs M0 non-proliferative vs MVI+/M2), CLCA graded
     M0/M1/M2 stratification, TCGA microvascular-only sensitivity, and native rich-clinical CV sensitivity.
  5. Track B (AMC-Korea), Track C (INSERM-France), Track D (MERiC-Basel, MSK-HCC curative/primary/LVI/panel),
     5-cohort OS meta-analysis (Proliferative, TP53/RB1, CTNNB1), TERT-promoter 3-cohort sub-track,
     routine-panel CNA/FGA incremental utility, and CLCA WGS (chromothripsis/ecDNA/chromoplexy/kataegis) test.
  6. CLCA censoring-integrity bounds (primary/pessimistic/optimistic) + bidirectional training-validation swap
     + TCGA multiple-imputation sensitivity (m = 10) + clinical decision-impact per 1,000 patients.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results"
TAB = ROOT / "_WORK/05_tables"
TAB.mkdir(parents=True, exist_ok=True)

SEED = 20261211
NBOOT = 1000
THR = [0.20, 0.40]
DCA_GRID = np.round(np.arange(0.05, 0.701, 0.01), 2)

BASE_A = ["non_early_stage", "vi", "logafp"]
GEN = ["prolif", "ctnnb1_class"]
CORE = ["TP53", "CTNNB1", "AXIN1", "ARID1A", "ARID2", "RB1", "KEAP1", "NFE2L2",
        "TSC1", "TSC2", "PIK3CA", "CDKN2A", "PTEN", "BAP1"]


# ----------------------------------------------------------------------------- helpers
def fit_lr(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    m.fit(X, y)
    return m


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def calib(y, p):
    lp = logit(p)
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    except Exception:  # noqa: BLE001
        slope, inter = np.nan, np.nan
    return float(inter), float(slope)


def recalibrate_intercept(y, p):
    """Steyerberg/Debray logistic intercept updating (calibration-in-the-large)."""
    lp = logit(p)
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return expit(lp + inter), float(inter)


def intercept_update(y, p):
    """One-dimensional Newton update of the logistic intercept. Pure NumPy, used inside the bootstrap."""
    y = np.asarray(y, float)
    lp = logit(np.asarray(p, float))
    a = 0.0
    for _ in range(25):
        pr = expit(lp + a)
        grad = float(np.sum(y - pr))
        hess = float(-np.sum(pr * (1.0 - pr)))
        if abs(hess) < 1e-10:
            break
        step = grad / hess
        a -= step
        if abs(step) < 1e-10:
            break
    return float(a)


def crossfit_recalibrate(y, p, n_splits=5, seed=1):
    """Estimate the intercept on held-out folds so the same outcomes are not used twice."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    out = np.array(p, copy=True)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    splits = int(min(n_splits, n_pos, n_neg))
    if splits < 2:
        return out
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=int(seed) % (2**31 - 1))
    for tr, te in skf.split(np.zeros(len(y)), y):
        a = intercept_update(y[tr], p[tr])
        out[te] = expit(logit(p[te]) + a)
    return out


def _strat_resample(y, rng):
    y = np.asarray(y).astype(int)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    return np.concatenate([
        rng.choice(pos, size=len(pos), replace=True),
        rng.choice(neg, size=len(neg), replace=True),
    ])


def _pct_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def pipeline_bootstrap_iecv(cc, cohorts, rng, nboot=2000, n_splits=5):
    """Cohort-stratified bootstrap that refits both logistic models and 5-fold cross-fit intercepts."""
    blocks = {}
    for k in cohorts:
        sub = cc[cc["cohort"] == k]
        blocks[k] = {
            "y": sub["er24"].to_numpy(dtype=int),
            "X0": sub[BASE_A].to_numpy(dtype=float),
            "X1": sub[BASE_A + GEN].to_numpy(dtype=float),
            "m0h": (sub["m0_histologic"] == 1).to_numpy(dtype=bool),
        }
    d_pool, nri_pool, idi_pool = [], [], []
    d_m0, nri_m0, idi_m0 = [], [], []
    dnb = {t: [] for t in (0.20, 0.30, 0.40)}
    dnb_m0 = {t: [] for t in (0.20, 0.30, 0.40)}
    dnb_coh = {k: {t: [] for t in (0.20, 0.30, 0.40)} for k in cohorts}
    per = {k: [] for k in cohorts}
    for b in range(nboot):
        draws = {k: _strat_resample(blocks[k]["y"], rng) for k in cohorts}
        ys, p0s, p1s, m0s = [], [], [], []
        per_b = {}
        dnb_coh_b = {}
        failed = False
        for k in cohorts:
            tr_keys = [j for j in cohorts if j != k]
            tr_y = np.concatenate([blocks[j]["y"][draws[j]] for j in tr_keys])
            if tr_y.min() == tr_y.max():
                failed = True
                break
            tr_X0 = np.vstack([blocks[j]["X0"][draws[j]] for j in tr_keys])
            tr_X1 = np.vstack([blocks[j]["X1"][draws[j]] for j in tr_keys])
            te = draws[k]
            y = blocks[k]["y"][te]
            if y.min() == y.max():
                failed = True
                break
            try:
                m0 = fit_lr(tr_X0, tr_y)
                m1 = fit_lr(tr_X1, tr_y)
            except Exception:  # noqa: BLE001
                failed = True
                break
            raw0 = m0.predict_proba(blocks[k]["X0"][te])[:, 1]
            raw1 = m1.predict_proba(blocks[k]["X1"][te])[:, 1]
            per_b[k] = float(roc_auc_score(y, raw1) - roc_auc_score(y, raw0))
            seed_b = int(rng.integers(0, 2**31 - 1))
            c0 = crossfit_recalibrate(y, raw0, n_splits=n_splits, seed=seed_b)
            c1 = crossfit_recalibrate(y, raw1, n_splits=n_splits, seed=seed_b + 1)
            dnb_coh_b[k] = {t: net_benefit(y, c1, t) - net_benefit(y, c0, t) for t in (0.20, 0.30, 0.40)}
            ys.append(y)
            p0s.append(c0)
            p1s.append(c1)
            m0s.append(blocks[k]["m0h"][te])
        if failed:
            continue
        for k in cohorts:
            per[k].append(per_b[k])
            for t in (0.20, 0.30, 0.40):
                dnb_coh[k][t].append(dnb_coh_b[k][t])
        y = np.concatenate(ys)
        p0 = np.concatenate(p0s)
        p1 = np.concatenate(p1s)
        m0_mask = np.concatenate(m0s)
        d_pool.append(float(roc_auc_score(y, p1) - roc_auc_score(y, p0)))
        ni = nri_idi(y, p0, p1)
        nri_pool.append(ni["nri_cont"])
        idi_pool.append(ni["idi"])
        for t in dnb:
            dnb[t].append(net_benefit(y, p1, t) - net_benefit(y, p0, t))
        if m0_mask.sum() >= 20 and y[m0_mask].min() != y[m0_mask].max():
            ym, p0m, p1m = y[m0_mask], p0[m0_mask], p1[m0_mask]
            d_m0.append(float(roc_auc_score(ym, p1m) - roc_auc_score(ym, p0m)))
            nim = nri_idi(ym, p0m, p1m)
            nri_m0.append(nim["nri_cont"])
            idi_m0.append(nim["idi"])
            for t in dnb_m0:
                dnb_m0[t].append(net_benefit(ym, p1m, t) - net_benefit(ym, p0m, t))
    return {
        "n_boot_requested": int(nboot),
        "n_boot_retained": int(len(d_pool)),
        "crossfit_splits": int(n_splits),
        "d_auc_ci": _pct_ci(d_pool),
        "nri_cont_ci": _pct_ci(nri_pool),
        "idi_ci": _pct_ci(idi_pool),
        "dnb_ci": {f"{t:.2f}": _pct_ci(v) for t, v in dnb.items()},
        "per_cohort_raw_d_auc_ci": {k: _pct_ci(per[k]) for k in cohorts},
        "per_cohort_recal_dnb_ci": {k: {f"{t:.2f}": _pct_ci(v) for t, v in dnb_coh[k].items()} for k in cohorts},
        "m0_histologic_d_auc_ci": _pct_ci(d_m0),
        "m0_histologic_nri_cont_ci": _pct_ci(nri_m0),
        "m0_histologic_idi_ci": _pct_ci(idi_m0),
        "m0_histologic_dnb_ci": {f"{t:.2f}": _pct_ci(v) for t, v in dnb_m0.items()},
    }


def cif_ipcw_brier(times, status, pi, tau=24.0):
    """IPCW Brier score for the recurrence cumulative incidence. Competing deaths are scored as non-events."""
    times = np.asarray(times, float)
    status = np.asarray(status, int)
    pi = np.clip(np.asarray(pi, float), 1e-6, 1 - 1e-6)
    observed = (status != 0).astype(int)
    uniq_t, surv = _km_censor_surv(times, observed)
    g_t = _eval_km_left(uniq_t, surv, times)
    g_tau = float(_eval_km_left(uniq_t, surv, np.array([tau + 1e-6]))[0])
    y = (status == 1).astype(float)
    early = (status != 0) & (times <= tau)
    past = times > tau
    w = np.zeros(len(times))
    w[early] = 1.0 / np.clip(g_t[early], 0.05, 1.0)
    w[past] = 1.0 / g_tau
    return float(np.sum(w * (y - pi) ** 2) / max(len(times), 1))


def missing_outcome_tipping(y, p0, p1, admin_mask, margin=0.02):
    """How many administrative non-events must be reclassified before delta AUC reaches +margin.

    Flips are ordered to favor the panel (largest positive score increment first). This is a
    boundary analysis, not an imputation of the missing dates.
    """
    y = np.asarray(y).astype(int)
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    admin_idx = np.flatnonzero(np.asarray(admin_mask).astype(bool) & (y == 0))
    inc = p1[admin_idx] - p0[admin_idx]
    order = admin_idx[np.argsort(-inc)]

    def dauc(yy):
        if len(np.unique(yy)) < 2:
            return np.nan
        return float(roc_auc_score(yy, p1) - roc_auc_score(yy, p0))

    base = dauc(y)
    curve = []
    for frac in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0):
        k = int(round(frac * len(order)))
        yy = y.copy()
        if k:
            yy[order[:k]] = 1
        curve.append({"fraction_flipped": frac, "n_flipped": int(k), "d_auc": dauc(yy)})
    k_star = None
    lo, hi = 0, len(order)
    while lo <= hi:
        mid = (lo + hi) // 2
        yy = y.copy()
        if mid:
            yy[order[:mid]] = 1
        if dauc(yy) >= margin:
            k_star = int(mid)
            hi = mid - 1
        else:
            lo = mid + 1
    return {
        "n_admin_nonevents": int(len(order)),
        "baseline_d_auc": base,
        "margin": float(margin),
        "n_flips_to_reach_margin_if_favorable_to_panel": k_star,
        "fraction_to_reach_margin": (None if k_star is None or len(order) == 0 else float(k_star / len(order))),
        "curve_favorable_to_panel": curve,
    }


def nri_idi(y, p0, p1):
    ev, ne = y == 1, y == 0
    up, dn = p1 > p0, p1 < p0
    nri_e = up[ev].mean() - dn[ev].mean()
    nri_n = dn[ne].mean() - up[ne].mean()
    c0 = np.digitize(p0, THR); c1 = np.digitize(p1, THR)
    cat_e = (c1[ev] > c0[ev]).mean() - (c1[ev] < c0[ev]).mean()
    cat_n = (c1[ne] < c0[ne]).mean() - (c1[ne] > c0[ne]).mean()
    idi = (p1[ev].mean() - p0[ev].mean()) - (p1[ne].mean() - p0[ne].mean())
    return {"nri_cont": float(nri_e + nri_n), "nri_cont_events": float(nri_e), "nri_cont_nonevents": float(nri_n),
            "nri_cat": float(cat_e + cat_n), "nri_cat_events": float(cat_e), "nri_cat_nonevents": float(cat_n),
            "idi": float(idi)}


def net_benefit(y, p, t):
    n = len(y)
    pos = p >= t
    tp = np.sum(pos & (y == 1)); fp = np.sum(pos & (y == 0))
    return float(tp / n - fp / n * t / (1 - t))


def delong(y, p0, p1):
    y = np.asarray(y); order = np.argsort(-y, kind="mergesort")
    y = y[order]; preds = np.vstack([p0, p1])[:, order]
    m = int(y.sum()); n = len(y) - m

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
    lvec = np.array([-1, 1])
    var = float(lvec @ s @ lvec)
    if var <= 1e-12:
        return float(aucs[1] - aucs[0]), 1.0
    z = (aucs[1] - aucs[0]) / np.sqrt(var)
    return float(aucs[1] - aucs[0]), float(2 * stats.norm.sf(abs(z)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(p), float(c - h), float(c + h))


def compare_preds(y, p0, p1, rng, nboot=NBOOT, label=""):
    y = np.asarray(y).astype(int); p0 = np.asarray(p0); p1 = np.asarray(p1)
    auc0, auc1 = float(roc_auc_score(y, p0)), float(roc_auc_score(y, p1))
    d_auc, p_delong = delong(y, p0, p1)
    ci0, cs0 = calib(y, p0); ci1, cs1 = calib(y, p1)
    br0, br1 = float(np.mean((p0 - y) ** 2)), float(np.mean((p1 - y) ** 2))
    ni = nri_idi(y, p0, p1)
    nb = {f"{t:.2f}": (net_benefit(y, p0, t), net_benefit(y, p1, t)) for t in (0.15, 0.20, 0.30, 0.40, 0.50)}
    boots = {"d_auc": [], "nri_cont": [], "nri_cat": [], "idi": [], "auc0": [], "auc1": [],
             **{f"dnb_{t}": [] for t in nb}}
    n = len(y)
    for _ in range(nboot):
        ix = rng.integers(0, n, n)
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        a0, a1 = roc_auc_score(yy, p0[ix]), roc_auc_score(yy, p1[ix])
        boots["auc0"].append(a0); boots["auc1"].append(a1); boots["d_auc"].append(a1 - a0)
        r = nri_idi(yy, p0[ix], p1[ix])
        boots["nri_cont"].append(r["nri_cont"]); boots["nri_cat"].append(r["nri_cat"]); boots["idi"].append(r["idi"])
        for t in nb:
            boots[f"dnb_{t}"].append(net_benefit(yy, p1[ix], float(t)) - net_benefit(yy, p0[ix], float(t)))
    q = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boots.items()}
    return {"label": label, "n": int(n), "events": int(y.sum()), "event_rate": float(y.mean()),
            "auc_base": auc0, "auc_base_ci": q["auc0"], "auc_enh": auc1, "auc_enh_ci": q["auc1"],
            "d_auc": d_auc, "d_auc_ci": q["d_auc"], "p_delong": p_delong,
            "cal_int_base": ci0, "cal_slope_base": cs0, "cal_int_enh": ci1, "cal_slope_enh": cs1,
            "brier_base": br0, "brier_enh": br1,
            **ni, "nri_cont_ci": q["nri_cont"], "nri_cat_ci": q["nri_cat"], "idi_ci": q["idi"],
            "nb": {t: {"base": float(v[0]), "enh": float(v[1]), "delta": float(v[1] - v[0]), "delta_ci": q[f"dnb_{t}"]}
                   for t, v in nb.items()}}


def dca_curve(y, p0, p1):
    y = np.asarray(y).astype(int)
    prev = y.mean()
    return [{"thr": float(t), "all": float(prev - (1 - prev) * t / (1 - t)),
             "base": net_benefit(y, p0, t), "enh": net_benefit(y, p1, t)} for t in DCA_GRID]


def calib_bins(y, p, k=5):
    q = pd.qcut(p, k, labels=False, duplicates="drop")
    return [{"pred": float(p[q == b].mean()), "obs": float(y[q == b].mean()), "n": int((q == b).sum())} for b in sorted(set(q))]


def _km_censor_surv(times, events):
    """Exact pure-NumPy Kaplan-Meier estimator for censoring distribution G(t)."""
    order = np.argsort(times, kind="mergesort")
    t_s = times[order]; c_s = (events[order] == 0).astype(int)
    uniq_t, idx_first, counts = np.unique(t_s, return_index=True, return_counts=True)
    n = len(times)
    n_risk = n - idx_first
    c_at_t = np.add.reduceat(c_s, idx_first)
    surv = np.cumprod(1.0 - c_at_t / np.maximum(n_risk, 1))
    return uniq_t, surv


def _eval_km_left(uniq_t, surv, query_t):
    """Left-continuous KM evaluation G(t-) clamped to [0.05, 1.0]."""
    pos = np.searchsorted(uniq_t, query_t, side="left") - 1
    out = np.where(pos >= 0, surv[np.maximum(pos, 0)], 1.0)
    return np.clip(out, 0.05, 1.0)


def ipcw_metrics(times, events, score, prob24=None, tau=24.0):
    """Inverse-probability-of-censoring weighted 24-month AUC, Uno's C-index (tau=24m), and IPCW Brier score."""
    times = np.asarray(times, float); events = np.asarray(events, int); score = np.asarray(score, float)
    uniq_t, surv = _km_censor_surv(times, events)
    g_t = _eval_km_left(uniq_t, surv, times)
    g_tau = float(_eval_km_left(uniq_t, surv, np.array([tau + 1e-6]))[0])

    # IPCW time-dependent AUC at tau (cumulative/dynamic, Blanche et al. 2013)
    cases = (events == 1) & (times <= tau)
    ctrls = times > tau
    w_case = 1.0 / g_t[cases]
    w_ctrl = np.full(ctrls.sum(), 1.0 / g_tau)
    s_case = score[cases]; s_ctrl = score[ctrls]
    if len(s_case) > 0 and len(s_ctrl) > 0:
        diff = s_case[:, None] - s_ctrl[None, :]
        conc = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        w_mat = w_case[:, None] * w_ctrl[None, :]
        ipcw_auc = float(np.sum(w_mat * conc) / np.sum(w_mat))
    else:
        ipcw_auc = np.nan

    # Uno's C-index truncated at tau (Uno et al. 2011)
    ev_idx = np.where(cases)[0]
    num_u, den_u = 0.0, 0.0
    for i in ev_idx:
        j_mask = times > times[i]
        if not np.any(j_mask):
            continue
        wi = 1.0 / (g_t[i] ** 2)
        c_ij = (score[i] > score[j_mask]).astype(float) + 0.5 * (score[i] == score[j_mask]).astype(float)
        num_u += wi * float(np.sum(c_ij))
        den_u += wi * float(np.sum(j_mask))
    uno_c = float(num_u / den_u) if den_u > 0 else np.nan

    # IPCW Brier score at tau (Graf et al. 1999)
    ipcw_brier = np.nan
    if prob24 is not None:
        prob24 = np.asarray(prob24, float)
        w = np.where(cases, 1.0 / g_t, np.where(ctrls, 1.0 / g_tau, 0.0))
        ipcw_brier = float(np.sum(w * (cases.astype(float) - prob24) ** 2) / len(times))
    return {"ipcw_auc24": ipcw_auc, "uno_c24": uno_c, "ipcw_brier24": ipcw_brier,
            "n_cases24": int(cases.sum()), "n_ctrls24": int(ctrls.sum()), "n_cens_lt24": int(((events == 0) & (times <= tau)).sum())}


def ipcw_compare(times, events, s0, s1, p0, p1, rng, nboot=500, tau=24.0):
    m0 = ipcw_metrics(times, events, s0, p0, tau)
    m1 = ipcw_metrics(times, events, s1, p1, tau)
    n = len(times)
    bd_auc, bd_c, bd_br = [], [], []
    for _ in range(nboot):
        ix = rng.integers(0, n, n)
        b0 = ipcw_metrics(times[ix], events[ix], s0[ix], p0[ix], tau)
        b1 = ipcw_metrics(times[ix], events[ix], s1[ix], p1[ix], tau)
        if not (np.isnan(b0["ipcw_auc24"]) or np.isnan(b1["ipcw_auc24"])):
            bd_auc.append(b1["ipcw_auc24"] - b0["ipcw_auc24"])
        if not (np.isnan(b0["uno_c24"]) or np.isnan(b1["uno_c24"])):
            bd_c.append(b1["uno_c24"] - b0["uno_c24"])
        if not (np.isnan(b0["ipcw_brier24"]) or np.isnan(b1["ipcw_brier24"])):
            bd_br.append(b1["ipcw_brier24"] - b0["ipcw_brier24"])
    return {"n": int(n), "events24": m0["n_cases24"], "ctrls24": m0["n_ctrls24"], "cens_lt24": m0["n_cens_lt24"],
            "ipcw_auc_base": m0["ipcw_auc24"], "ipcw_auc_enh": m1["ipcw_auc24"],
            "d_ipcw_auc": m1["ipcw_auc24"] - m0["ipcw_auc24"],
            "d_ipcw_auc_ci": (float(np.percentile(bd_auc, 2.5)), float(np.percentile(bd_auc, 97.5))),
            "uno_c_base": m0["uno_c24"], "uno_c_enh": m1["uno_c24"],
            "d_uno_c": m1["uno_c24"] - m0["uno_c24"],
            "d_uno_c_ci": (float(np.percentile(bd_c, 2.5)), float(np.percentile(bd_c, 97.5))),
            "ipcw_brier_base": m0["ipcw_brier24"], "ipcw_brier_enh": m1["ipcw_brier24"],
            "d_ipcw_brier": m1["ipcw_brier24"] - m0["ipcw_brier24"],
            "d_ipcw_brier_ci": (float(np.percentile(bd_br, 2.5)), float(np.percentile(bd_br, 97.5)))}


def cv_oof(df, base, enh, outcome, rng_seed, folds=10, reps=50):
    X0 = df[base].values.astype(float); X1 = df[enh].values.astype(float); y = df[outcome].values.astype(int)
    p0 = np.zeros(len(y)); p1 = np.zeros(len(y))
    for r in range(reps):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rng_seed + r)
        for tr, te in skf.split(X0, y):
            p0[te] += fit_lr(X0[tr], y[tr]).predict_proba(X0[te])[:, 1]
            p1[te] += fit_lr(X1[tr], y[tr]).predict_proba(X1[te])[:, 1]
    return y, p0 / reps, p1 / reps


def glm_or(df, cols, outcome):
    X = sm.add_constant(df[cols].astype(float))
    f = sm.GLM(df[outcome].astype(float), X, family=sm.families.Binomial()).fit()
    ci = f.conf_int()
    return {c: {"or": float(np.exp(f.params[c])), "lo": float(np.exp(ci.loc[c, 0])), "hi": float(np.exp(ci.loc[c, 1])),
                "p": float(f.pvalues[c]), "beta": float(f.params[c]), "se": float(f.bse[c])} for c in cols}, f


def cox(df, cols, time, event, penal=0.0):
    d = df[cols + [time, event]].dropna().astype(float)
    cph = CoxPHFitter(penalizer=penal)
    cph.fit(d, duration_col=time, event_col=event)
    s = cph.summary
    res = {c: {"hr": float(s.loc[c, "exp(coef)"]), "lo": float(s.loc[c, "exp(coef) lower 95%"]),
               "hi": float(s.loc[c, "exp(coef) upper 95%"]), "p": float(s.loc[c, "p"]),
               "beta": float(s.loc[c, "coef"]), "se": float(s.loc[c, "se(coef)"])} for c in cols}
    return res, cph, d


def cindex_compare(d, base, enh, time, event, rng, nboot=400):
    def fitc(dd, cols):
        c = CoxPHFitter(); c.fit(dd[cols + [time, event]], duration_col=time, event_col=event); return c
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
        except Exception:  # noqa: BLE001
            continue
        o0 = cidx(b0, b, base) - cidx(b0, d, base); o1 = cidx(b1, b, enh) - cidx(b1, d, enh)
        opt0.append(o0); opt1.append(o1)
        if len(oob_ix) >= 20 and d.iloc[oob_ix][event].sum() >= 5:
            oob = d.iloc[oob_ix]
            oob_d.append(cidx(b1, oob, enh) - cidx(b0, oob, base))
    c0c, c1c = a0 - np.mean(opt0), a1 - np.mean(opt1)
    # Center OOB bootstrap distribution on the Harrell optimism-corrected point estimate
    d_pt = float(c1c - c0c)
    oob_arr = np.asarray(oob_d, float)
    se_oob = float(np.std(oob_arr, ddof=1)) if len(oob_arr) > 5 else np.nan
    ci_lo, ci_hi = float(d_pt - 1.96 * se_oob), float(d_pt + 1.96 * se_oob)
    return {"n": int(n), "events": int(d[event].sum()), "c_base_apparent": a0, "c_enh_apparent": a1,
            "c_base_corrected": float(c0c), "c_enh_corrected": float(c1c), "d_c_corrected": d_pt,
            "d_c_boot_ci": (ci_lo, ci_hi)}


def dl_meta(est, se):
    est = np.asarray(est, float); se = np.asarray(se, float)
    w = 1 / se ** 2
    fe = np.sum(w * est) / np.sum(w)
    qv = np.sum(w * (est - fe) ** 2); dfree = len(est) - 1
    tau2 = max(0.0, (qv - dfree) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if dfree > 0 else 0.0
    wr = 1 / (se ** 2 + tau2)
    re = np.sum(wr * est) / np.sum(wr); sre = np.sqrt(1 / np.sum(wr))
    i2 = max(0.0, (qv - dfree) / qv) if qv > 0 else 0.0
    return {"pooled": float(np.exp(re)), "lo": float(np.exp(re - 1.96 * sre)), "hi": float(np.exp(re + 1.96 * sre)),
            "p": float(2 * stats.norm.sf(abs(re / sre))), "i2": float(i2), "tau2": float(tau2),
            "q_p": float(stats.chi2.sf(qv, dfree)) if dfree > 0 else 1.0}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ----------------------------------------------------------------------------- main
def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(RES / "analysis_dataset.csv")
    flow = json.loads((RES / "cohort_flow.json").read_text())
    M: dict = {"seed": SEED, "n_boot": NBOOT, "cohort_flow": flow}

    # 1. Descriptive cohort summary + regional genomic split
    desc = {}
    t1_rows = []
    for coh, g in df.groupby("cohort", sort=False):
        seqd = g[g["sequenced"] == 1]
        d = {"n": int(len(g)), "n_sequenced": int(len(seqd)), "track": g["track"].iloc[0], "region": g["region"].iloc[0],
             "platform": g["platform"].iloc[0], "age_median": float(g["age"].median()), "age_q1": float(g["age"].quantile(.25)),
             "age_q3": float(g["age"].quantile(.75)),
             "male_n": int(g["male"].sum()) if g["male"].notna().any() else None,
             "male_pct": float(100 * g["male"].mean()) if g["male"].notna().any() else None,
             "hbv_pct": float(100 * g["hbv"].mean()) if g["hbv"].notna().any() else None,
             "hcv_pct": float(100 * g["hcv"].mean()) if g["hcv"].notna().any() else None,
             "cirrhosis_pct": float(100 * g["cirrhosis"].mean()) if g["cirrhosis"].notna().any() else None,
             "vi_known": int(g["vi"].notna().sum()), "vi_pos": int((g["vi"] == 1).sum()),
             "vi_pct": float(100 * g["vi"].mean()) if g["vi"].notna().any() else None,
             "stage_known": int(g["stage3"].notna().sum()),
             "non_early_pct": float(100 * g["non_early_stage"].mean()) if g["non_early_stage"].notna().any() else None,
             "stage_adv_pct": float(100 * (g["stage3"] == 2).mean() / g["stage3"].notna().mean()) if g["stage3"].notna().any() else None,
             "afp400_pct": float(100 * g["afp_ge400"].mean()) if g["afp_ge400"].notna().any() else None,
             "er24_n": int(g["er24"].notna().sum()), "er24_events": int((g["er24"] == 1).sum()),
             "er24_pct": float(100 * g["er24"].mean()) if g["er24"].notna().any() else None,
             "os_n": int((g["os_m"].notna() & g["os_status"].notna()).sum()),
             "os_deaths": int(((g["os_status"] == 1) & g["os_m"].notna() & g["os_status"].notna()).sum()),
             "os_median_fu": float(g["os_m"].median()) if g["os_m"].notna().any() else None,
             "archetype": {k: int(v) for k, v in seqd["archetype"].value_counts().items()},
             "archetype_pct": {k: float(100 * v / len(seqd)) for k, v in seqd["archetype"].value_counts().items()},
             "gene_pct": {gn: float(100 * seqd[gn].mean()) for gn in CORE + ["ALB", "APOB", "TERTp"]},
             "gene_n": {gn: int(seqd[gn].sum()) for gn in CORE + ["ALB", "APOB", "TERTp"]}}
        desc[coh] = d
        t1_rows.append({"Cohort": coh, "Track": d["track"], "Region": d["region"], "Platform": d["platform"],
                        "N": d["n"], "Sequenced": d["n_sequenced"],
                        "Age_med_IQR": f"{d['age_median']:.0f} ({d['age_q1']:.0f}-{d['age_q3']:.0f})",
                        "Male_pct": d["male_pct"], "HBV_pct": d["hbv_pct"], "VI_pct": d["vi_pct"],
                        "ER24_n": d["er24_n"], "ER24_events": d["er24_events"],
                        "OS_n": d["os_n"], "OS_deaths": d["os_deaths"],
                        "Prolif_pct": d["archetype_pct"].get("Proliferative", 0),
                        "CTNNB1_pct": d["archetype_pct"].get("CTNNB1", 0),
                        "TERTp_pct": d["gene_pct"]["TERTp"]})
    pd.DataFrame(t1_rows).to_csv(TAB / "Table1_cohorts.csv", index=False)

    # Regional / overall totals
    seq_all = df[df["sequenced"] == 1]
    ea = seq_all[seq_all["cohort"].isin(["CLCA", "CHCC-HBV", "AMC-Korea"])]
    we = seq_all[seq_all["cohort"].isin(["INSERM-France", "MERiC-Basel", "MSK-HCC"])]
    M["overall_genomic_summary"] = {
        "n_analysed": int(len(df)), "n_sequenced": int(len(seq_all)),
        "total_prolif_n": int(seq_all["prolif"].sum()), "total_prolif_pct": float(100 * seq_all["prolif"].mean()),
        "total_ctnnb1_class_n": int(seq_all["ctnnb1_class"].sum()), "total_ctnnb1_class_pct": float(100 * seq_all["ctnnb1_class"].mean()),
        "total_ctnnb1_any_pct": float(100 * seq_all["CTNNB1"].mean()),
        "total_tp53_pct": float(100 * seq_all["TP53"].mean()),
        "east_asia_n": int(len(ea)), "east_asia_prolif_pct": float(100 * ea["prolif"].mean()),
        "east_asia_tp53_pct": float(100 * ea["TP53"].mean()), "east_asia_ctnnb1_any_pct": float(100 * ea["CTNNB1"].mean()),
        "west_n": int(len(we)), "west_prolif_pct": float(100 * we["prolif"].mean()),
        "west_tp53_pct": float(100 * we["TP53"].mean()), "west_ctnnb1_any_pct": float(100 * we["CTNNB1"].mean()),
        "p_prolif_ea_vs_west": float(stats.fisher_exact([[ea["prolif"].sum(), len(ea) - ea["prolif"].sum()],
                                                         [we["prolif"].sum(), len(we) - we["prolif"].sum()]])[1]),
        "p_ctnnb1_ea_vs_west": float(stats.fisher_exact([[ea["CTNNB1"].sum(), len(ea) - ea["CTNNB1"].sum()],
                                                         [we["CTNNB1"].sum(), len(we) - we["CTNNB1"].sum()]])[1]),
        "total_os_n": int((df["os_m"].notna() & df["os_status"].notna()).sum()),
        "total_os_deaths": int(((df["os_status"] == 1) & df["os_m"].notna()).sum()),
    }
    M["descriptive"] = desc

    # Staging-vascular invasion collinearity audit
    collin = {}
    for c in ["CLCA", "CHCC-HBV", "TCGA-LIHC", "MERiC-Basel"]:
        s = df[df["cohort"] == c].dropna(subset=["stage3", "vi"])
        collin[c] = {"n": int(len(s)),
                     "stage2_vi_pos": int(((s["stage3"] == 2) & (s["vi"] == 1)).sum()),
                     "stage2_total": int((s["stage3"] == 2).sum()),
                     "stage01_vi_pos": int(((s["stage3"] < 2) & (s["vi"] == 1)).sum()),
                     "stage01_total": int((s["stage3"] < 2).sum()),
                     "concordance_stage2_vi_pct": float(100 * ((s["stage3"] == 2) == (s["vi"] == 1)).mean())}
    M["staging_collinearity_audit"] = collin

    # 2. Track A IECV (non-collinear baseline BASE_A = non_early_stage + vi + logafp)
    A = df[(df["track"] == "A") & (df["sequenced"] == 1)].copy()
    cohortsA = ["CLCA", "CHCC-HBV", "TCGA-LIHC"]
    cc = A.dropna(subset=BASE_A + ["er24"]).copy()
    M["trackA_complete_case_n"] = {c: int((cc["cohort"] == c).sum()) for c in cohortsA}
    M["trackA_complete_case_events"] = {c: int(cc.loc[cc["cohort"] == c, "er24"].sum()) for c in cohortsA}

    iecv, oof_raw_list, oof_rec_list = {}, [], []
    for k in cohortsA:
        tr, te = cc[cc["cohort"] != k], cc[cc["cohort"] == k]
        m0 = fit_lr(tr[BASE_A].values, tr["er24"].values.astype(int))
        m1 = fit_lr(tr[BASE_A + GEN].values, tr["er24"].values.astype(int))
        p0_raw = m0.predict_proba(te[BASE_A].values)[:, 1]
        p1_raw = m1.predict_proba(te[BASE_A + GEN].values)[:, 1]
        y = te["er24"].values.astype(int)
        # Cross-fit intercept update: the intercept for a patient is fit without that patient's outcome.
        p0_rec = crossfit_recalibrate(y, p0_raw, n_splits=5, seed=SEED + 17 + cohortsA.index(k))
        p1_rec = crossfit_recalibrate(y, p1_raw, n_splits=5, seed=SEED + 41 + cohortsA.index(k))
        # Same-sample intercept is retained only as a leakage audit and is not the evaluated risk.
        p0_leaky, int_shift0 = recalibrate_intercept(y, p0_raw)
        p1_leaky, int_shift1 = recalibrate_intercept(y, p1_raw)

        r_raw = compare_preds(y, p0_raw, p1_raw, rng, label=f"held-out {k} (raw transport)")
        r_rec = compare_preds(y, p0_rec, p1_rec, rng, nboot=400, label=f"held-out {k} (cross-fit recalibrated)")
        r_raw["recalibrated"] = {kk: r_rec[kk] for kk in ("cal_int_base", "cal_slope_base", "cal_int_enh", "cal_slope_enh",
                                                           "brier_base", "brier_enh", "nri_cat", "nri_cat_ci", "nb")}
        r_raw["intercept_shift_base"] = int_shift0
        r_raw["intercept_shift_enh"] = int_shift1
        r_raw["recalibration"] = "5-fold cross-fit intercept; same-sample intercept stored only as leakage audit"
        r_raw["leaky_same_sample_d_auc"] = float(roc_auc_score(y, p1_leaky) - roc_auc_score(y, p0_leaky))
        r_raw["dca"] = dca_curve(y, p0_rec, p1_rec)
        r_raw["dca_raw"] = dca_curve(y, p0_raw, p1_raw)
        r_raw["calib_bins_enh_raw"] = calib_bins(y, p1_raw)
        r_raw["calib_bins_base_raw"] = calib_bins(y, p0_raw)
        r_raw["calib_bins_enh_rec"] = calib_bins(y, p1_rec)
        r_raw["calib_bins_base_rec"] = calib_bins(y, p0_rec)
        r_raw["train_cohorts"] = [c for c in cohortsA if c != k]
        r_raw["coef_enh"] = dict(zip(["intercept"] + BASE_A + GEN, [float(m1.intercept_[0])] + [float(v) for v in m1.coef_[0]]))

        # Continuous-time IPCW 24-month AUC, Uno's C, and IPCW Brier on ALL patients (no <24m censoring exclusion!)
        if k in ("CHCC-HBV", "TCGA-LIHC"):
            tt = A[(A["cohort"] == k)].dropna(subset=BASE_A + ["rfs_m", "rec_status"])
            lp0 = m0.decision_function(tt[BASE_A].values); lp1 = m1.decision_function(tt[BASE_A + GEN].values)
            pr0 = m0.predict_proba(tt[BASE_A].values)[:, 1]; pr1 = m1.predict_proba(tt[BASE_A + GEN].values)[:, 1]
            r_raw["ipcw"] = ipcw_compare(tt["rfs_m"].values, tt["rec_status"].values.astype(int), lp0, lp1, pr0, pr1, rng, nboot=500, tau=24.0)
            # Also Harrell C at 24m
            t24 = np.minimum(tt["rfs_m"].values, 24); e24 = ((tt["rec_status"] == 1) & (tt["rfs_m"] <= 24)).astype(int).values
            c0 = float(concordance_index(t24, -lp0, e24)); c1 = float(concordance_index(t24, -lp1, e24))
            r_raw["harrell_c24"] = {"n": int(len(tt)), "events24": int(e24.sum()), "c_base": c0, "c_enh": c1, "d_c": c1 - c0}

        iecv[k] = r_raw
        keep_cols = ["cohort", "patient", "vi", "mvi_grade", "prolif", "ctnnb1_class", "er24",
                     "rfs_m", "rec_status", "hbv", "m0_histologic", "admin_non_event"]
        tmp = te[keep_cols].copy()
        tmp["p0_raw"], tmp["p1_raw"] = p0_raw, p1_raw
        tmp["p0_rec"], tmp["p1_rec"] = p0_rec, p1_rec
        tmp["p0_leaky"], tmp["p1_leaky"] = p0_leaky, p1_leaky
        oof_rec_list.append(tmp)

    oof = pd.concat(oof_rec_list, ignore_index=True)
    # Pooled IECV. Discrimination after intercept updating uses cross-fit risks.
    # Raw transport is the calibration audit. Same-sample intercept updating is the leakage audit.
    pooled_rec = compare_preds(oof["er24"].values, oof["p0_rec"].values, oof["p1_rec"].values, rng, nboot=400,
                               label="pooled IECV (cross-fit recalibrated)")
    pooled_raw = compare_preds(oof["er24"].values, oof["p0_raw"].values, oof["p1_raw"].values, rng, nboot=400,
                               label="pooled IECV (raw transport)")
    pooled_leaky_d = float(roc_auc_score(oof["er24"], oof["p1_leaky"]) - roc_auc_score(oof["er24"], oof["p0_leaky"]))
    print("Pipeline bootstrap (2000 replicates; refit models + 5-fold cross-fit intercepts)...", flush=True)
    pipe_boot = pipeline_bootstrap_iecv(cc, cohortsA, rng, nboot=2000, n_splits=5)
    for k in cohortsA:
        iecv[k]["d_auc_ci_fixed_predictions"] = iecv[k]["d_auc_ci"]
        iecv[k]["d_auc_ci"] = pipe_boot["per_cohort_raw_d_auc_ci"][k]
        for t, ci in pipe_boot["per_cohort_recal_dnb_ci"][k].items():
            if t in iecv[k]["recalibrated"]["nb"]:
                iecv[k]["recalibrated"]["nb"][t]["delta_ci_fixed_predictions"] = iecv[k]["recalibrated"]["nb"][t]["delta_ci"]
                iecv[k]["recalibrated"]["nb"][t]["delta_ci"] = ci
    pooled_rec["d_auc_ci_fixed_predictions"] = pooled_rec["d_auc_ci"]
    pooled_rec["nri_cont_ci_fixed_predictions"] = pooled_rec["nri_cont_ci"]
    pooled_rec["d_auc_ci"] = pipe_boot["d_auc_ci"]
    pooled_rec["nri_cont_ci"] = pipe_boot["nri_cont_ci"]
    pooled_rec["idi_ci"] = pipe_boot["idi_ci"]
    for t, ci in pipe_boot["dnb_ci"].items():
        if t in pooled_rec["nb"]:
            pooled_rec["nb"][t]["delta_ci_fixed_predictions"] = pooled_rec["nb"][t]["delta_ci"]
            pooled_rec["nb"][t]["delta_ci"] = ci
    pooled_rec["uncertainty"] = "2000-replicate cohort-stratified bootstrap refitting both models and 5-fold cross-fit intercepts"
    M["trackA_pipeline_bootstrap"] = pipe_boot
    M["trackA_leaky_recalibration_audit"] = {
        "pooled_d_auc_same_sample_intercept": pooled_leaky_d,
        "note": "Same-sample intercept updating uses the evaluated outcomes. It is not the reported performance.",
    }
    dlo, dhi = pipe_boot["d_auc_ci"]
    M["clinical_margin"] = {
        "delta_auc_margin": 0.02,
        "point_d_auc_crossfit": pooled_rec["d_auc"],
        "pipeline_bootstrap_ci": pipe_boot["d_auc_ci"],
        "ci_includes_zero": bool(dlo < 0 < dhi),
        "upper_ci_below_0_02": bool(dhi < 0.02),
        "lower_ci_above_minus_0_02": bool(dlo > -0.02),
    }
    pooled_rec["dca"] = dca_curve(oof["er24"].values, oof["p0_rec"].values, oof["p1_rec"].values)
    pooled_rec["calib_bins_base"] = calib_bins(oof["er24"].values, oof["p0_rec"].values)
    pooled_rec["calib_bins_enh"] = calib_bins(oof["er24"].values, oof["p1_rec"].values)
    # Reclassification matrix (pooled recalibrated IECV, <20% / 20-40% / >=40%)
    c0 = np.digitize(oof["p0_rec"], THR); c1 = np.digitize(oof["p1_rec"], THR)
    recl = {}
    for lab, mask in [("events", oof["er24"] == 1), ("nonevents", oof["er24"] == 0)]:
        tab = pd.crosstab(pd.Series(c0[mask.values], name="base"), pd.Series(c1[mask.values], name="enh")).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
        recl[lab] = tab.values.tolist()
    pooled_rec["reclass_table"] = recl
    # Random-effects meta of delta AUC across held-out Track A cohorts
    se_d = [(iecv[k]["d_auc_ci"][1] - iecv[k]["d_auc_ci"][0]) / (2 * 1.96) for k in cohortsA]
    est_d = [iecv[k]["d_auc"] for k in cohortsA]
    w = 1 / np.square(se_d); fe = np.sum(w * est_d) / np.sum(w)
    qv = np.sum(w * (np.array(est_d) - fe) ** 2)
    tau2 = max(0, (qv - 2) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    wr = 1 / (np.square(se_d) + tau2); re = np.sum(wr * est_d) / np.sum(wr); sre = np.sqrt(1 / np.sum(wr))
    pooled_rec["re_meta_d_auc"] = {"est": float(re), "lo": float(re - 1.96 * sre), "hi": float(re + 1.96 * sre),
                                   "i2": float(max(0, (qv - 2) / qv)) if qv > 0 else 0.0}
    M["trackA_iecv"] = iecv
    M["trackA_pooled"] = pooled_rec
    M["trackA_pooled_raw_audit"] = {kk: pooled_raw[kk] for kk in ("auc_base", "auc_enh", "d_auc", "d_auc_ci", "cal_int_base", "cal_slope_base", "brier_base", "brier_enh")}
    oof.to_csv(RES / "trackA_iecv_oof_predictions.csv", index=False)

    # Track A development model (cohort-adjusted fixed effects)
    cc_fe = cc.copy()
    for k in cohortsA[1:]:
        cc_fe[f"coh_{k}"] = (cc_fe["cohort"] == k).astype(int)
    fe_cols = [f"coh_{k}" for k in cohortsA[1:]]
    ors_enh, f_enh = glm_or(cc_fe, BASE_A + GEN + fe_cols, "er24")
    ors_base, f_base = glm_or(cc_fe, BASE_A + fe_cols, "er24")
    lr_stat = 2 * (f_enh.llf - f_base.llf)
    M["trackA_dev_model"] = {"n": int(len(cc_fe)), "events": int(cc_fe["er24"].sum()),
                             "or_enh": {k: ors_enh[k] for k in BASE_A + GEN},
                             "or_base": {k: ors_base[k] for k in BASE_A},
                             "lr_chi2": float(lr_stat), "lr_df": 2, "lr_p": float(stats.chi2.sf(lr_stat, 2)),
                             "coef_enh": {k: float(v) for k, v in f_enh.params.items()}}
    # Gene-level and TP53/RB1-narrow specifications
    gl = ["TP53", "RB1", "AXIN1", "ARID1A", "CTNNB1"]
    ors_gl, f_gl = glm_or(cc_fe, BASE_A + gl + fe_cols, "er24")
    M["trackA_gene_level"] = {"or": {k: ors_gl[k] for k in BASE_A + gl},
                              "lr_chi2": float(2 * (f_gl.llf - f_base.llf)),
                              "lr_p_vs_base": float(stats.chi2.sf(2 * (f_gl.llf - f_base.llf), len(gl)))}
    ors_tr, f_tr = glm_or(cc_fe, BASE_A + ["tp53_rb1"] + fe_cols, "er24")
    M["trackA_tp53rb1_sensitivity"] = {"or": ors_tr["tp53_rb1"], "lr_p_vs_base": float(stats.chi2.sf(2 * (f_tr.llf - f_base.llf), 1))}
    # Per-cohort adjusted ORs + random-effects meta
    per = {}
    for k in cohortsA:
        o, _ = glm_or(cc[cc["cohort"] == k], BASE_A + GEN, "er24")
        per[k] = o
    M["trackA_per_cohort_or"] = per
    M["trackA_prolif_or_meta"] = dl_meta([per[k]["prolif"]["beta"] for k in cohortsA], [per[k]["prolif"]["se"] for k in cohortsA])
    M["trackA_ctnnb1_or_meta"] = dl_meta([per[k]["ctnnb1_class"]["beta"] for k in cohortsA], [per[k]["ctnnb1_class"]["se"] for k in cohortsA])

    # 3. Native rich-clinical within-cohort repeated 10-fold CV sensitivity (proves results hold with full local pathology)
    native = {}
    cl_n = A[A["cohort"] == "CLCA"].dropna(subset=["mvi_grade", "size_cm", "multifocal", "logafp", "grade_high", "er24"]).copy()
    cl_n["mvi_m1"] = (cl_n["mvi_grade"] == "M1").astype(int); cl_n["mvi_m2"] = (cl_n["mvi_grade"] == "M2").astype(int)
    b_cl = ["mvi_m1", "mvi_m2", "size_cm", "multifocal", "logafp", "grade_high"]
    y, p0, p1 = cv_oof(cl_n, b_cl, b_cl + GEN, "er24", SEED + 31, folds=10, reps=30)
    native["CLCA_rich_native"] = compare_preds(y, p0, p1, rng, nboot=500, label="CLCA rich native CV")

    ch_n = A[A["cohort"] == "CHCC-HBV"].dropna(subset=["non_early_stage", "vi", "size_cm", "multifocal", "logafp", "er24"]).copy()
    b_ch = ["non_early_stage", "vi", "size_cm", "multifocal", "logafp"]
    y, p0, p1 = cv_oof(ch_n, b_ch, b_ch + GEN, "er24", SEED + 32, folds=10, reps=30)
    native["CHCC_rich_native"] = compare_preds(y, p0, p1, rng, nboot=500, label="CHCC-HBV rich native CV")

    tc_n = A[A["cohort"] == "TCGA-LIHC"].dropna(subset=["non_early_stage", "vi", "logafp", "grade_high", "er24"]).copy()
    b_tc = ["non_early_stage", "vi", "logafp", "grade_high"]
    y, p0, p1 = cv_oof(tc_n, b_tc, b_tc + GEN, "er24", SEED + 33, folds=10, reps=30)
    native["TCGA_rich_native"] = compare_preds(y, p0, p1, rng, nboot=500, label="TCGA-LIHC rich native CV")

    # TCGA recorded vascular invasion, excluding macroscopic invasion.
    # "Absent" is the stored label for the source value None, which pandas would otherwise read as missing.
    tc_mic = A[(A["cohort"] == "TCGA-LIHC") & (A["mvi_grade"].isin(["Absent", "Micro"]))].dropna(subset=BASE_A + ["er24"])
    trn_t = cc[cc["cohort"] != "TCGA-LIHC"]
    m0t = fit_lr(trn_t[BASE_A].values, trn_t["er24"].values.astype(int))
    m1t = fit_lr(trn_t[BASE_A + GEN].values, trn_t["er24"].values.astype(int))
    native["TCGA_micro_only_iecv"] = compare_preds(tc_mic["er24"].values.astype(int),
                                                   m0t.predict_proba(tc_mic[BASE_A].values)[:, 1],
                                                   m1t.predict_proba(tc_mic[BASE_A + GEN].values)[:, 1], rng, nboot=500, label="TCGA Micro-only IECV")
    M["native_rich_sensitivity"] = native

    # 4. CLCA censoring-integrity sensitivity + bidirectional swap + TCGA MI
    sens = {}
    trn_c = cc[cc["cohort"] != "CLCA"]
    m0c = fit_lr(trn_c[BASE_A].values, trn_c["er24"].values.astype(int))
    m1c = fit_lr(trn_c[BASE_A + GEN].values, trn_c["er24"].values.astype(int))
    for lab, col in [("primary_last_event_cutoff", "er24"), ("pessimistic_2020_cutoff", "er24_pess"), ("optimistic_all_disease_free", "er24_optim")]:
        te = A[A["cohort"] == "CLCA"].dropna(subset=BASE_A + [col])
        r = compare_preds(te[col].values.astype(int), m0c.predict_proba(te[BASE_A].values)[:, 1],
                          m1c.predict_proba(te[BASE_A + GEN].values)[:, 1], rng, nboot=500, label=lab)
        o, _ = glm_or(te.assign(yy=te[col]), BASE_A + GEN, "yy")
        r["prolif_or_within_clca"] = o["prolif"]
        sens[lab] = r
    swap = {}
    trn_cl = cc[cc["cohort"] == "CLCA"]
    m0s = fit_lr(trn_cl[BASE_A].values, trn_cl["er24"].values.astype(int))
    m1s = fit_lr(trn_cl[BASE_A + GEN].values, trn_cl["er24"].values.astype(int))
    for k in ["CHCC-HBV", "TCGA-LIHC"]:
        te = cc[cc["cohort"] == k]
        swap[f"CLCA_to_{k}"] = compare_preds(te["er24"].values.astype(int), m0s.predict_proba(te[BASE_A].values)[:, 1],
                                             m1s.predict_proba(te[BASE_A + GEN].values)[:, 1], rng, nboot=500, label=f"CLCA->{k}")
    swap["continuous_to_CLCA"] = {kk: iecv["CLCA"][kk] for kk in ("auc_base", "auc_enh", "d_auc", "d_auc_ci", "nri_cont", "idi")}
    M["clca_censoring_sensitivity"] = sens
    M["bidirectional_swap"] = swap

    # TCGA Multiple Imputation (m = 10)
    tt_mi = A[(A["cohort"] == "TCGA-LIHC") & A["er24"].notna()].copy()
    mi_d, mi_a0, mi_a1 = [], [], []
    for mm in range(10):
        imp = IterativeImputer(sample_posterior=True, random_state=SEED + mm, max_iter=25)
        cols = BASE_A + GEN + ["er24", "age", "grade_high"]
        Z = pd.DataFrame(imp.fit_transform(tt_mi[cols]), columns=cols)
        Z["non_early_stage"] = Z["non_early_stage"].round().clip(0, 1); Z["vi"] = Z["vi"].round().clip(0, 1)
        p0 = m0t.predict_proba(Z[BASE_A].values)[:, 1]; p1 = m1t.predict_proba(Z[BASE_A + GEN].values)[:, 1]
        y = tt_mi["er24"].values.astype(int)
        a0, a1 = roc_auc_score(y, p0), roc_auc_score(y, p1)
        mi_a0.append(a0); mi_a1.append(a1); mi_d.append(a1 - a0)
    M["tcga_mi_sensitivity"] = {"n": int(len(tt_mi)), "events": int(tt_mi["er24"].sum()),
                                "auc_base": float(np.mean(mi_a0)), "auc_enh": float(np.mean(mi_a1)),
                                "d_auc": float(np.mean(mi_d)), "d_auc_range": (float(np.min(mi_d)), float(np.max(mi_d)))}

    # 5. Occult high-risk M0 stratification + CLCA M0/M1/M2 graded analysis
    occ = {}
    occ_b, occ_se = [], []
    for k in cohortsA:
        g = A[A["cohort"] == k].dropna(subset=["vi", "er24"])
        m0g = g[g["vi"] == 0]; mp = g[g["vi"] == 1]
        res = {}
        for lab, sub in [("M0_proliferative", m0g[m0g["prolif"] == 1]), ("M0_non_proliferative", m0g[m0g["prolif"] == 0]),
                         ("MVI_positive", mp), ("MVI_positive_proliferative", mp[mp["prolif"] == 1]), ("MVI_positive_non_proliferative", mp[mp["prolif"] == 0])]:
            kk, nn = int(sub["er24"].sum()), int(len(sub))
            pr, lo, hi = wilson(kk, nn)
            res[lab] = {"events": kk, "n": nn, "rate": pr, "lo": lo, "hi": hi}
        adj = ["non_early_stage", "logafp"]
        mm = m0g.dropna(subset=adj)
        o, _ = glm_or(mm, ["prolif"] + adj, "er24")
        res["or_prolif_within_negative_adj"] = o["prolif"]; res["n_or"] = int(len(mm))
        res["negative_definition"] = {
            "CLCA": "histologic M0",
            "CHCC-HBV": "tumor-thrombus negative; not histologic M0",
            "TCGA-LIHC": "recorded absence of vascular invasion; not graded M0/M1/M2",
        }[k]
        if k != "CHCC-HBV":
            occ_b.append(o["prolif"]["beta"]); occ_se.append(o["prolif"]["se"])
        a = m0g[m0g["prolif"] == 1]["er24"].values; b = mp["er24"].values; a2 = m0g[m0g["prolif"] == 0]["er24"].values
        bd1 = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(NBOOT)]
        bd2 = [rng.choice(a, len(a)).mean() - rng.choice(a2, len(a2)).mean() for _ in range(NBOOT)]
        res["rd_M0prolif_minus_MVIpos"] = {"rd": float(a.mean() - b.mean()), "lo": float(np.percentile(bd1, 2.5)), "hi": float(np.percentile(bd1, 97.5))}
        res["rd_M0prolif_minus_M0non"] = {"rd": float(a.mean() - a2.mean()), "lo": float(np.percentile(bd2, 2.5)), "hi": float(np.percentile(bd2, 97.5))}
        occ[k] = res
    occ["meta_or_prolif_within_histologic_or_noVI"] = dl_meta(occ_b, occ_se)
    occ["meta_or_note"] = "Random-effects odds ratio excludes CHCC-HBV, whose negative stratum is tumor thrombus rather than histologic M0."

    # Three-group model on CLCA histologic MVI and TCGA recorded vascular invasion. CHCC thrombus is excluded.
    g3 = cc_fe[cc_fe["cohort"] != "CHCC-HBV"].copy()
    fe_hist = [c for c in fe_cols if c != "coh_CHCC-HBV" and c in g3.columns]
    g3["grp_m0p"] = ((g3["vi"] == 0) & (g3["prolif"] == 1)).astype(int); g3["grp_mvi"] = (g3["vi"] == 1).astype(int)
    o3, f3 = glm_or(g3, ["grp_m0p", "grp_mvi", "non_early_stage", "logafp"] + fe_hist, "er24")
    cov3 = f3.cov_params()
    diff3 = f3.params["grp_m0p"] - f3.params["grp_mvi"]
    sd3 = np.sqrt(cov3.loc["grp_m0p", "grp_m0p"] + cov3.loc["grp_mvi", "grp_mvi"] - 2 * cov3.loc["grp_m0p", "grp_mvi"])
    occ["pooled_three_group"] = {"n": int(len(g3)), "cohorts": "CLCA and TCGA-LIHC",
                                 "or_m0prolif_vs_m0other": o3["grp_m0p"], "or_mvi_vs_m0other": o3["grp_mvi"],
                                 "ratio_m0prolif_vs_mvi": {"or": float(np.exp(diff3)), "lo": float(np.exp(diff3 - 1.96 * sd3)),
                                                           "hi": float(np.exp(diff3 + 1.96 * sd3)), "p": float(2 * stats.norm.sf(abs(diff3 / sd3)))}}

    # CLCA graded M0 / M1 / M2 x archetype AND overall M0/M1/M2 rates
    cg = A[A["cohort"] == "CLCA"].dropna(subset=["er24", "mvi_grade"])
    occ["clca_graded"] = {f"{mg}_{'P' if pv else 'NP'}": dict(zip(["events", "n", "rate", "lo", "hi"],
                          [int(s["er24"].sum()), int(len(s))] + list(wilson(int(s["er24"].sum()), int(len(s))))))
                          for mg in ["M0", "M1", "M2"] for pv in [1, 0]
                          for s in [cg[(cg["mvi_grade"] == mg) & (cg["prolif"] == pv)]]}
    occ["clca_mvi_overall"] = {mg: dict(zip(["events", "n", "rate", "lo", "hi"],
                               [int(s["er24"].sum()), int(len(s))] + list(wilson(int(s["er24"].sum()), int(len(s))))))
                               for mg in ["M0", "M1", "M2"] for s in [cg[cg["mvi_grade"] == mg]]}
    # Fisher test M2 vs M0/M1 for ER24
    ct_m2_er = [[int(cg[cg["mvi_grade"] == "M2"]["er24"].sum()), int((cg[cg["mvi_grade"] == "M2"]["er24"] == 0).sum())],
                [int(cg[cg["mvi_grade"].isin(["M0", "M1"])]["er24"].sum()), int((cg[cg["mvi_grade"].isin(["M0", "M1"])]["er24"] == 0).sum())]]
    or_m2_er, p_m2_er = stats.fisher_exact(ct_m2_er)
    occ["clca_m2_vs_m01_er24"] = {"or": float(or_m2_er), "p": float(p_m2_er)}
    # Genomic enrichment in M2 vs M0/M1 across all 484 CLCA patients with MVI
    cl_m = A[A["cohort"] == "CLCA"].dropna(subset=["mvi_grade"]).copy()
    cl_m["is_m2"] = (cl_m["mvi_grade"] == "M2").astype(int)
    m2_gen = {}
    for gname in ["prolif", "tp53_rb1", "TP53", "CTNNB1", "AXIN1", "ARID1A", "RB1", "TERTp"]:
        o_m2, _ = glm_or(cl_m, [gname], "is_m2")
        o_m2_adj, _ = glm_or(cl_m.dropna(subset=["logafp"]), [gname, "logafp"], "is_m2")
        m2_gen[gname] = {"unadj": o_m2[gname], "adj_afp": o_m2_adj[gname],
                         "prev_m0": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M0", gname].mean()),
                         "prev_m1": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M1", gname].mean()),
                         "prev_m2": float(100 * cl_m.loc[cl_m["mvi_grade"] == "M2", gname].mean())}
    occ["clca_m2_genomic_enrichment"] = m2_gen

    # Histologic-negative reclassification. CHCC tumor-thrombus-negative patients are not included.
    m0o = oof[oof["m0_histologic"] == 1].copy()
    c0m = np.digitize(m0o["p0_rec"], THR); c1m = np.digitize(m0o["p1_rec"], THR)
    up, dn = c1m > c0m, c1m < c0m
    m0_cmp = compare_preds(m0o["er24"].values, m0o["p0_rec"].values, m0o["p1_rec"].values, rng, nboot=500,
                           label="Histologic M0 or TCGA no vascular invasion (cross-fit)")
    m0_cmp["d_auc_ci_fixed_predictions"] = m0_cmp["d_auc_ci"]
    m0_cmp["nri_cont_ci_fixed_predictions"] = m0_cmp["nri_cont_ci"]
    m0_cmp["idi_ci_fixed_predictions"] = m0_cmp["idi_ci"]
    m0_cmp["d_auc_ci"] = pipe_boot["m0_histologic_d_auc_ci"]
    m0_cmp["nri_cont_ci"] = pipe_boot["m0_histologic_nri_cont_ci"]
    m0_cmp["idi_ci"] = pipe_boot["m0_histologic_idi_ci"]
    for t, ci in pipe_boot["m0_histologic_dnb_ci"].items():
        if t in m0_cmp["nb"]:
            m0_cmp["nb"][t]["delta_ci_fixed_predictions"] = m0_cmp["nb"][t]["delta_ci"]
            m0_cmp["nb"][t]["delta_ci"] = ci
    ref_pos = oof[(oof["cohort"].isin(["CLCA", "TCGA-LIHC"])) & (oof["vi"] == 1)]
    occ["m0_iecv_reclassification"] = {
        "definition": "CLCA histologic M0 and TCGA recorded absence of vascular invasion",
        "n_chcc_thrombus_negative_excluded": int(((oof["cohort"] == "CHCC-HBV") & (oof["vi"] == 0)).sum()),
        "n_clca_m0": int((m0o["cohort"] == "CLCA").sum()),
        "n_tcga_no_vi": int((m0o["cohort"] == "TCGA-LIHC").sum()),
        "n_m0": int(len(m0o)), "events": int(m0o["er24"].sum()),
        "moved_up": int(up.sum()), "moved_up_events": int(m0o.loc[up, "er24"].sum()),
        "moved_up_admin_nonevents": int(m0o.loc[up, "admin_non_event"].sum()),
        "moved_up_er24_rate": float(m0o.loc[up, "er24"].mean()) if up.any() else None,
        "moved_down": int(dn.sum()), "moved_down_events": int(m0o.loc[dn, "er24"].sum()),
        "moved_down_er24_rate": float(m0o.loc[dn, "er24"].mean()) if dn.any() else None,
        "unchanged_er24_rate": float(m0o.loc[~up & ~dn, "er24"].mean()),
        "mvi_pos_rate_ref": float(ref_pos["er24"].mean()) if len(ref_pos) else None,
        **{f"m0_{kk}": m0_cmp[kk] for kk in ("n", "events", "auc_base", "auc_enh", "d_auc", "d_auc_ci", "d_auc_ci_fixed_predictions", "p_delong",
                                             "nri_cont", "nri_cont_ci", "nri_cat", "nri_cat_ci", "idi", "idi_ci", "nb")}}
    M["occult_m0"] = occ

    # 6. Fine-Gray + Aalen-Johansen CIF (from R)
    fg_path = RES / "fine_gray_results.json"
    M["fine_gray"] = json.loads(fg_path.read_text()) if fg_path.exists() else {}

    # 7. Track B: AMC-Korea (continuous DFS/OS + IPCW 24m + frozen genomic LP)
    B = df[df["cohort"] == "AMC-Korea"].copy()
    baseB = ["age", "cirrhosis", "grade_high"]
    Bc = B.dropna(subset=baseB + ["er24"]).copy()
    y, p0, p1 = cv_oof(Bc, baseB, baseB + GEN, "er24", SEED)
    tb = compare_preds(y, p0, p1, rng, label="AMC repeated CV")
    tb["dca"] = dca_curve(y, p0, p1)
    # IPCW 24m in full AMC (n=231) via repeated CV Cox LP
    Bfull = B.dropna(subset=baseB + GEN + ["rfs_m", "rec_status"]).copy()
    s0_amc, s1_amc = np.zeros(len(Bfull)), np.zeros(len(Bfull))
    p0_amc, p1_amc = np.zeros(len(Bfull)), np.zeros(len(Bfull))
    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    ev24_amc = ((Bfull["rec_status"] == 1) & (Bfull["rfs_m"] <= 24)).astype(int).values
    for tr, te in skf.split(Bfull, ev24_amc):
        c0x = CoxPHFitter().fit(Bfull.iloc[tr][baseB + ["rfs_m", "rec_status"]], "rfs_m", "rec_status")
        c1x = CoxPHFitter().fit(Bfull.iloc[tr][baseB + GEN + ["rfs_m", "rec_status"]], "rfs_m", "rec_status")
        s0_amc[te] = c0x.predict_log_partial_hazard(Bfull.iloc[te][baseB]).values
        s1_amc[te] = c1x.predict_log_partial_hazard(Bfull.iloc[te][baseB + GEN]).values
        p0_amc[te] = 1.0 - c0x.predict_survival_function(Bfull.iloc[te][baseB], times=[24.0]).values.ravel()
        p1_amc[te] = 1.0 - c1x.predict_survival_function(Bfull.iloc[te][baseB + GEN], times=[24.0]).values.ravel()
    tb["ipcw"] = ipcw_compare(Bfull["rfs_m"].values, Bfull["rec_status"].values.astype(int), s0_amc, s1_amc, p0_amc, p1_amc, rng, nboot=500, tau=24.0)
    # Frozen Track A genomic slope
    beta_g = np.array([M["trackA_dev_model"]["coef_enh"]["prolif"], M["trackA_dev_model"]["coef_enh"]["ctnnb1_class"]])
    Bc["glp"] = Bc[GEN].values @ beta_g
    o_fz, f_fz = glm_or(Bc, baseB + ["glp"], "er24")
    _, f_b0 = glm_or(Bc, baseB, "er24")
    tb["frozen_genomic_slope"] = {"beta": o_fz["glp"]["beta"], "lo": float(np.log(o_fz["glp"]["lo"])),
                                  "hi": float(np.log(o_fz["glp"]["hi"])), "lr_p": float(stats.chi2.sf(2 * (f_fz.llf - f_b0.llf), 1))}
    o_b, _ = glm_or(Bc, baseB + GEN, "er24"); tb["or"] = o_b
    hr_dfs, _, _ = cox(B, baseB + GEN, "rfs_m", "rec_status"); tb["cox_dfs"] = hr_dfs
    hr_rb1, _, _ = cox(B, baseB + ["RB1"], "rfs_m", "rec_status"); tb["cox_dfs_rb1"] = hr_rb1["RB1"]
    tb["c_dfs"] = cindex_compare(Bfull[baseB + GEN + ["rfs_m", "rec_status"]].astype(float), baseB, baseB + GEN, "rfs_m", "rec_status", rng, nboot=400)
    hr_os, _, _ = cox(B, baseB + GEN, "os_m", "os_status"); tb["cox_os"] = hr_os
    M["trackB_amc"] = tb

    # 8. Track C: INSERM-France cross-sectional VI + 6-cohort VI coupling meta
    C = df[df["cohort"] == "INSERM-France"].copy()
    baseC = ["bclc_bc", "afp_gt20", "size_cm"]
    Cc = C.dropna(subset=baseC + ["vi"])
    y, p0, p1 = cv_oof(Cc, baseC, baseC + GEN, "vi", SEED + 7)
    tc = compare_preds(y, p0, p1, rng, label="INSERM VI repeated CV")
    o_c, _ = glm_or(Cc, baseC + GEN, "vi"); tc["or"] = o_c
    o_t, _ = glm_or(Cc, baseC + GEN + ["TERTp"], "vi"); tc["or_tert"] = o_t["TERTp"]
    M["trackC_inserm"] = tc

    via = {}
    for k, adj in [("CLCA", ["logafp"]), ("CHCC-HBV", ["logafp"]), ("TCGA-LIHC", ["logafp"]),
                   ("INSERM-France", ["afp_gt20"]), ("MERiC-Basel", []), ("MSK-HCC", [])]:
        g = df[(df["cohort"] == k) & (df["sequenced"] == 1)].dropna(subset=["vi"] + adj)
        o, _ = glm_or(g, ["prolif", "ctnnb1_class"] + adj, "vi")
        via[k] = {"n": int(len(g)), "vi_pos": int(g["vi"].sum()), "prolif": o["prolif"], "ctnnb1": o["ctnnb1_class"], "adj": adj}
    via["meta_prolif_6cohort"] = dl_meta([via[k]["prolif"]["beta"] for k in via], [via[k]["prolif"]["se"] for k in via])
    via["meta_ctnnb1_6cohort"] = dl_meta([via[k]["ctnnb1"]["beta"] for k in via if k != "meta_prolif_6cohort"],
                                         [via[k]["ctnnb1"]["se"] for k in via if k != "meta_prolif_6cohort"])
    M["vi_association"] = via

    # 9. Track D: MERiC-Basel & MSK-HCC OS (incl. curative, primary-only, LVI, TERTp)
    D = {}
    me = df[df["cohort"] == "MERiC-Basel"].copy()
    baseM = ["non_early_stage", "vi", "cirrhosis"]
    hr_m, _, d_me = cox(me, baseM + GEN, "os_m", "os_status")
    D["MERiC-Basel"] = {"cox": hr_m, "c": cindex_compare(d_me, baseM, baseM + GEN, "os_m", "os_status", rng, nboot=400)}

    sk = df[df["cohort"] == "MSK-HCC"].copy()
    baseK = ["metastasis", "multifocal", "cirrhosis", "viral"]
    hr_k, _, d_sk = cox(sk, baseK + GEN, "os_m", "os_status")
    D["MSK-HCC"] = {"cox": hr_k, "c": cindex_compare(d_sk, baseK, baseK + GEN, "os_m", "os_status", rng, nboot=400)}
    n_nonprimary = int(((sk["curative"] == 1) & (sk["sample_type"] != "Primary")).sum())
    cur = sk[sk["curative_primary"] == 1]
    hr_cur, _, d_cur = cox(cur, ["multifocal", "cirrhosis"] + GEN, "os_m", "os_status")
    D["MSK-HCC_curative"] = {
        "definition": "curative-intent surgery restricted to a primary-tumor specimen",
        "n_flagged_curative": int((sk["curative"] == 1).sum()),
        "n_excluded_nonprimary_specimens": n_nonprimary,
        "cox": hr_cur,
        "c": cindex_compare(d_cur, ["multifocal", "cirrhosis"], ["multifocal", "cirrhosis"] + GEN, "os_m", "os_status", rng, nboot=400),
    }
    prim = sk[sk["sample_type"] == "Primary"]
    hr_pr, _, d_pr = cox(prim, baseK + GEN, "os_m", "os_status")
    D["MSK-HCC_primary_only"] = {"cox": hr_pr, "n": int(len(d_pr)), "events": int(d_pr["os_status"].sum())}
    lv = sk.dropna(subset=["vi"])
    hr_lv, _, d_lv = cox(lv, ["vi", "prolif"], "os_m", "os_status")
    D["MSK-HCC_lvi_subset"] = {"cox": hr_lv, "n": int(len(d_lv)), "events": int(d_lv["os_status"].sum())}
    hr_tk, _, d_tk = cox(sk, baseK + GEN + ["TERTp"], "os_m", "os_status")
    D["MSK-HCC_tert"] = {"cox": hr_tk["TERTp"], "n": int(len(d_tk))}
    M["trackD"] = D

    # 10. 5-cohort OS meta-analysis (Proliferative, CTNNB1, and narrow TP53/RB1)
    osm = {}
    specs_os = {"AMC-Korea": ["age", "cirrhosis", "grade_high"], "CHCC-HBV": BASE_A, "TCGA-LIHC": BASE_A,
                "MERiC-Basel": baseM, "MSK-HCC": baseK}
    for k, bs in specs_os.items():
        g = df[(df["cohort"] == k) & (df["sequenced"] == 1)]
        hr, _, dd = cox(g, bs + GEN, "os_m", "os_status")
        hr_tr, _, _ = cox(g, bs + ["tp53_rb1"], "os_m", "os_status")
        osm[k] = {"n": int(len(dd)), "deaths": int(dd["os_status"].sum()),
                  "prolif": hr["prolif"], "ctnnb1": hr["ctnnb1_class"], "tp53_rb1": hr_tr["tp53_rb1"], "adj": bs}
    osm["meta_prolif"] = dl_meta([osm[k]["prolif"]["beta"] for k in specs_os], [osm[k]["prolif"]["se"] for k in specs_os])
    osm["meta_ctnnb1"] = dl_meta([osm[k]["ctnnb1"]["beta"] for k in specs_os], [osm[k]["ctnnb1"]["se"] for k in specs_os])
    osm["meta_tp53_rb1"] = dl_meta([osm[k]["tp53_rb1"]["beta"] for k in specs_os], [osm[k]["tp53_rb1"]["se"] for k in specs_os])
    M["os_meta"] = osm

    # 11. Subgroups (ancestry + etiology transportability on recalibrated IECV)
    sub = {}
    tcga_anc = df[df["cohort"] == "TCGA-LIHC"].set_index("patient")["ancestry"]
    oo = oof.copy(); oo["anc"] = oo["patient"].map(tcga_anc)
    hbv_pos = oo["cohort"].isin(["CLCA", "CHCC-HBV"]) & (oo["hbv"] == 1)
    hbv_neg_n = int((oo["cohort"].isin(["CLCA", "CHCC-HBV"]) & (oo["hbv"] != 1)).sum())
    for lab, mask in [("TCGA_EAS", (oo["cohort"] == "TCGA-LIHC") & (oo["anc"] == "EAS")),
                      ("TCGA_EUR", (oo["cohort"] == "TCGA-LIHC") & (oo["anc"] == "EUR")),
                      ("EastAsian_HBV_positive", hbv_pos)]:
        s = oo[mask]
        sub[lab] = compare_preds(s["er24"].values, s["p0_rec"].values, s["p1_rec"].values, rng, nboot=400, label=lab)
    sub["EastAsian_HBV_positive"]["n_hbv_negative_excluded"] = hbv_neg_n
    M["subgroups"] = sub

    cl_o = oof[oof["cohort"] == "CLCA"]
    M["clca_missing_outcome_tipping"] = missing_outcome_tipping(
        cl_o["er24"].values, cl_o["p0_raw"].values, cl_o["p1_raw"].values, cl_o["admin_non_event"].values, margin=0.02)

    cif_path = RES / "fine_gray_oof_cif.csv"
    if cif_path.exists():
        cif_o = pd.read_csv(cif_path)
        cif_perf = {}
        for coh, g in cif_o.groupby("cohort"):
            g = g.dropna(subset=["cif_base", "cif_enh", "time", "status"]).copy()
            if len(g) < 30:
                continue
            b0 = cif_ipcw_brier(g["time"].values, g["status"].values.astype(int), g["cif_base"].values)
            b1 = cif_ipcw_brier(g["time"].values, g["status"].values.astype(int), g["cif_enh"].values)
            known = g[(g["status"].isin([1, 2])) | (g["time"] > 24)].copy()
            yk = (known["status"] == 1).astype(int).values
            cmp = compare_preds(yk, known["cif_base"].values, known["cif_enh"].values, rng, nboot=400,
                                label=f"{coh} OOF CIF")
            cif_perf[coh] = {
                "n_oof": int(len(g)),
                "n_known_24m": int(len(known)),
                "events24": int(yk.sum()),
                "competing_deaths_scored_as_nonevents": int((known["status"] == 2).sum()),
                "ipcw_brier_base": b0,
                "ipcw_brier_enh": b1,
                "d_ipcw_brier": float(b1 - b0),
                "auc_base": cmp["auc_base"],
                "auc_enh": cmp["auc_enh"],
                "d_auc": cmp["d_auc"],
                "d_auc_ci": cmp["d_auc_ci"],
                "p_delong": cmp["p_delong"],
                "cal_int_base": cmp["cal_int_base"],
                "cal_slope_base": cmp["cal_slope_base"],
                "cal_int_enh": cmp["cal_int_enh"],
                "cal_slope_enh": cmp["cal_slope_enh"],
                "nb": cmp["nb"],
                "mean_predicted_base": float(g["cif_base"].mean()),
                "mean_predicted_enh": float(g["cif_enh"].mean()),
            }
        M["dated_cohort_cif_performance"] = cif_perf

    # 12. WGS vs routine panel in CLCA (chromothripsis, ecDNA, chromoplexy, kataegis)
    cl = A[A["cohort"] == "CLCA"].dropna(subset=BASE_A + ["er24"]).copy()
    cl["cth_any"] = (cl["chromothripsis"] > 0).astype(int); cl["ecdna_any"] = (cl["ecdna"] > 0).astype(int)
    cl["cplx_any"] = (cl["chromoplexy"] > 0).astype(int); cl["log_kat"] = np.log1p(cl["kataegis"])
    wgs = ["cth_any", "ecdna_any", "cplx_any", "log_kat"]
    y, p0, p1 = cv_oof(cl, BASE_A, BASE_A + GEN, "er24", SEED + 11)
    w_cp = compare_preds(y, p0, p1, rng, nboot=500, label="CLCA clinical vs clinical+panel (CV)")
    y2, q0, q1 = cv_oof(cl, BASE_A + GEN, BASE_A + GEN + wgs, "er24", SEED + 13)
    w_pw = compare_preds(y2, q0, q1, rng, nboot=500, label="CLCA clinical+panel vs +WGS SV (CV)")
    w_pw["dca"] = dca_curve(y2, q0, q1)
    o_w, f_w = glm_or(cl, BASE_A + GEN + wgs, "er24")
    _, f_p = glm_or(cl, BASE_A + GEN, "er24")
    M["wgs_vs_panel"] = {"clinical_vs_panel": w_cp, "panel_vs_panel_wgs": w_pw,
                         "or_wgs": {k: o_w[k] for k in wgs}, "lr_p_wgs_vs_panel": float(stats.chi2.sf(2 * (f_w.llf - f_p.llf), len(wgs))),
                         "prevalence": {k: float(100 * cl[k].mean()) for k in ["cth_any", "ecdna_any", "cplx_any"]}}

    # 13. TERT promoter 3-cohort covered sub-track
    tert = {"prevalence_pct": {k: desc[k]["gene_pct"]["TERTp"] for k in desc}}
    o_tc, f_tc = glm_or(cl, BASE_A + GEN + ["TERTp"], "er24")
    tert["clca_er24"] = {**o_tc["TERTp"], "lr_p": float(stats.chi2.sf(2 * (f_tc.llf - f_p.llf), 1)), "n": int(len(cl))}
    tert["inserm_vi"] = M["trackC_inserm"]["or_tert"]
    tert["msk_os"] = D["MSK-HCC_tert"]["cox"]
    y3, r0, r1 = cv_oof(cl, BASE_A + GEN, BASE_A + GEN + ["TERTp"], "er24", SEED + 17)
    tert["clca_cv"] = compare_preds(y3, r0, r1, rng, nboot=500, label="CLCA panel vs panel+TERTp")
    M["tert_subtrack"] = tert

    # 14. Routine-panel CNA (11q13 CCND1/FGF19, MYC, CDKN2A) & FGA incremental utility
    cna_res = {}
    cna_cols = ["cna_11q13", "cna_MYC", "cna_CDKN2A"]
    for coh, bs, tcol, ecol, use_fga in [
        ("AMC-Korea", baseB, "rfs_m", "rec_status", False),
        ("TCGA-LIHC", BASE_A, "rfs_m", "rec_status", True),
        ("MSK-HCC", baseK, "os_m", "os_status", True),
    ]:
        s = df[(df["cohort"] == coh) & (df["sequenced"] == 1) & (df["cna_profiled"] == 1)].copy()
        extra = cna_cols + (["fga"] if use_fga else [])
        sub_c = s[bs + GEN + extra + [tcol, ecol]].dropna().astype(float)
        hr_cna, _, _ = cox(sub_c, bs + GEN + extra, tcol, ecol)
        cc_cna = cindex_compare(sub_c, bs + GEN, bs + GEN + extra, tcol, ecol, rng, nboot=300)
        cna_res[coh] = {"n_profiled": int(len(s)), "n_complete": int(len(sub_c)), "endpoint": tcol,
                        "ccnd1_fgf19_pct": float(100 * s["cna_11q13"].mean()),
                        "myc_pct": float(100 * s["cna_MYC"].mean()),
                        "cdkn2a_del_pct": float(100 * s["cna_CDKN2A"].mean()),
                        "cox": {k: hr_cna[k] for k in extra}, "c_increment": cc_cna}
    M["cna_fga_incremental"] = cna_res

    # 15. Table 2 (IECV & multi-track summary) + Table 3 (decision impact per 1,000 patients)
    t2_rows = []
    for lab, r in [("Pooled IECV (cross-fit recalibrated)", pooled_rec)] + [(f"Held-out {k}", iecv[k]) for k in cohortsA] + [
        ("Track B: AMC-Korea (10-fold CV)", tb), ("Track C: INSERM-France VI (10-fold CV)", tc),
        ("CLCA WGS SV vs Panel (10-fold CV)", w_pw), ("Pathologic M0 Subgroup (IECV)", m0_cmp)
    ]:
        t2_rows.append({"Cohort_Track": lab, "N": r["n"], "Events": r["events"],
                        "AUC_base": r["auc_base"], "AUC_enh": r["auc_enh"], "dAUC": r["d_auc"],
                        "dAUC_lo": r["d_auc_ci"][0], "dAUC_hi": r["d_auc_ci"][1], "p_DeLong": r["p_delong"],
                        "CalSlope_base": r["cal_slope_base"], "CalSlope_enh": r["cal_slope_enh"],
                        "Brier_base": r["brier_base"], "Brier_enh": r["brier_enh"],
                        "NRI_cont": r["nri_cont"], "NRI_cat": r["nri_cat"], "IDI": r["idi"]})
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_iecv_performance.csv", index=False)

    t3 = []
    for lab, nb_dict in [
        ("Pooled IECV (Track A, recalibrated)", pooled_rec["nb"]),
        ("Held-out CLCA (recalibrated)", iecv["CLCA"]["recalibrated"]["nb"]),
        ("Held-out CHCC-HBV (recalibrated)", iecv["CHCC-HBV"]["recalibrated"]["nb"]),
        ("Held-out TCGA-LIHC (recalibrated)", iecv["TCGA-LIHC"]["recalibrated"]["nb"]),
        ("Histologic M0 / no recorded VI (recalibrated)", m0_cmp["nb"]),
    ]:
        for t in ("0.20", "0.30", "0.40"):
            v = nb_dict[t]; tf = float(t)
            t3.append({"population": lab, "threshold": tf, "nb_base_per1000": 1000 * v["base"],
                       "nb_enh_per1000": 1000 * v["enh"], "delta_tp_per1000": 1000 * v["delta"],
                       "delta_ci_lo": 1000 * v["delta_ci"][0], "delta_ci_hi": 1000 * v["delta_ci"][1],
                       "fewer_unnecessary_per1000": 1000 * v["delta"] / (tf / (1 - tf))})
    M["table3_decision_impact"] = t3
    pd.DataFrame(t3).to_csv(TAB / "Table3_decision_impact.csv", index=False)

    # Save master JSON
    (RES / "master_results.json").write_text(json.dumps(clean(M), indent=1))
    print("=== MASTER RESULTS FROZEN ===")
    print("Collinearity audit:", json.dumps(collin))
    for k in cohortsA:
        r = iecv[k]
        print(f"IECV {k:10s}: N={r['n']} ev={r['events']} AUC0={r['auc_base']:.3f} AUC1={r['auc_enh']:.3f} dAUC={r['d_auc']:+.3f} ({r['d_auc_ci'][0]:+.3f},{r['d_auc_ci'][1]:+.3f}) p={r['p_delong']:.3f} rawSlope={r['cal_slope_base']:.2f}->{r['cal_slope_enh']:.2f} NRIc={r['nri_cont']:+.3f} IDI={r['idi']:+.4f}")
        if "ipcw" in r:
            ip = r["ipcw"]
            print(f"  IPCW {k:8s}: N={ip['n']} ev24={ip['events24']} cens<24={ip['cens_lt24']} AUC24={ip['ipcw_auc_base']:.3f}->{ip['ipcw_auc_enh']:.3f} (d={ip['d_ipcw_auc']:+.3f}, CI {ip['d_ipcw_auc_ci'][0]:+.3f}..{ip['d_ipcw_auc_ci'][1]:+.3f}) UnoC={ip['uno_c_base']:.3f}->{ip['uno_c_enh']:.3f} Brier={ip['ipcw_brier_base']:.3f}->{ip['ipcw_brier_enh']:.3f}")
    print(f"POOLED REC    : N={pooled_rec['n']} ev={pooled_rec['events']} AUC0={pooled_rec['auc_base']:.3f} AUC1={pooled_rec['auc_enh']:.3f} dAUC={pooled_rec['d_auc']:+.3f} ({pooled_rec['d_auc_ci'][0]:+.3f},{pooled_rec['d_auc_ci'][1]:+.3f}) p={pooled_rec['p_delong']:.3f} NRIc={pooled_rec['nri_cont']:+.3f} NRIcat={pooled_rec['nri_cat']:+.3f} IDI={pooled_rec['idi']:+.4f}")
    print(f"POOLED RAW    : AUC0={pooled_raw['auc_base']:.3f} AUC1={pooled_raw['auc_enh']:.3f} calSlope0={pooled_raw['cal_slope_base']:.2f}")
    print("AMC IPCW      :", tb["ipcw"])
    print("NATIVE RICH   :", {k: (v["n"], round(v["auc_base"], 3), round(v["auc_enh"], 3), round(v["d_auc"], 3), round(v["p_delong"], 3)) for k, v in native.items()})
    print("VI 6-COH META :", via["meta_prolif_6cohort"])
    print("OS 5-COH META : prolif=", osm["meta_prolif"], "tp53_rb1=", osm["meta_tp53_rb1"], "ctnnb1=", osm["meta_ctnnb1"])
    print("CNA/FGA INC   :", {k: (v["n_complete"], round(v["c_increment"]["c_base_corrected"], 3), round(v["c_increment"]["c_enh_corrected"], 3), round(v["c_increment"]["d_c_corrected"], 3)) for k, v in cna_res.items()})
    print("WGS vs PANEL  :", round(w_pw["auc_base"], 3), "->", round(w_pw["auc_enh"], 3), f"dAUC={w_pw['d_auc']:+.3f}", w_pw["d_auc_ci"], "LRp=", M["wgs_vs_panel"]["lr_p_wgs_vs_panel"])


if __name__ == "__main__":
    main()
