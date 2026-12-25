#!/usr/bin/env Rscript
# ==============================================================================
# Primary Bidirectional Cross-Cohort Competing-Risk Modeling Engine
# Fine-Gray External Validation Engine (R 4.5.3 + cmprsk + survival)
#
# Strict mathematical safeguards:
#   1. Zero CLCA un-dated disease-free controls (n=217) in survival validation.
#   2. Strict out-of-cohort transport: train_cohort ∩ test_cohort == ∅.
#   3. Strict censoring preservation: <24m censored stays status=0 (IPCW);
#      aligned non-recurrence deaths <=24m coded status=2 (competing event).
#   4. Exact unrounded Wald P-values: 2*pnorm(-abs(coef/se)) (NEVER summary(crr)$coef[,5]).
#   5. Full IEEE-754 double precision JSON export via jsonlite::write_json(..., digits=NA).
# ==============================================================================

suppressPackageStartupMessages({
  library(cmprsk)
  library(survival)
  library(jsonlite)
})

cargs <- commandArgs(trailingOnly = FALSE)
raw_file <- gsub("~\\+~", " ", sub("--file=", "", cargs[grep("--file=", cargs)]))
here <- dirname(normalizePath(raw_file))
res_dir <- file.path(dirname(here), "03_results")
ver_dir <- file.path(dirname(here), "06_verification")
dir.create(ver_dir, showWarnings = FALSE, recursive = TRUE)

SEED <- 20261211L
NBOOT <- 2000L
TAU <- 24.0
DCA_GRID <- round(seq(0.05, 0.65, by = 0.01), 2)

d <- read.csv(file.path(res_dir, "analysis_dataset.csv"), stringsAsFactors = FALSE)

# --- HARD ASSERTION 1: CLCA un-dated disease-free controls NEVER coded as er24 negatives ---
clca_bug_n <- sum(d$cohort == "CLCA" & !is.na(d$rec_status) & d$rec_status == 0 & !is.na(d$er24))
stopifnot("CLCA un-dated disease-free controls leaked into er24!" = clca_bug_n == 0L)

# --- Helper: Fit Fine-Gray with tight tolerance (1e-12) ---
fit_crr_tight <- function(tt, st, X) {
  crr(ftime = tt, fstatus = st, cov1 = as.matrix(X), failcode = 1, cencode = 0,
      gtol = 1e-12, maxiter = 100)
}

# --- Helper: Exact unrounded Wald table (NEVER summary(fit)$coef[,5]!) ---
crr_exact_table <- function(fit, varnames) {
  b <- as.numeric(fit$coef)
  V <- as.matrix(fit$var)
  se <- sqrt(diag(V))
  z <- b / se
  p <- 2.0 * pnorm(-abs(z))
  shr <- exp(b)
  lo <- exp(b - qnorm(0.975) * se)
  hi <- exp(b + qnorm(0.975) * se)
  out <- list()
  for (i in seq_along(varnames)) {
    out[[varnames[i]]] <- list(
      beta = b[i], se = se[i], z = z[i], p = p[i],
      shr = shr[i], lo = lo[i], hi = hi[i]
    )
  }
  out
}

# --- Helper: Predict 24-month CIF from cmprsk::crr ---
predict_cif_at <- function(fit, covmat, tau = 24.0) {
  covmat <- as.matrix(covmat)
  if (nrow(covmat) == 0) return(numeric(0))
  pr <- predict(fit, cov1 = covmat)
  times <- pr[, 1]
  idx <- which(times <= tau + 1e-12)
  if (length(idx) == 0) return(rep(0.0, nrow(covmat)))
  as.numeric(pr[max(idx), -1, drop = TRUE])
}

# --- Helper: Exact censoring KM G(t-) & G(tau) per cohort ---
# Censoring event is status == 0; events (status %in% c(1,2)) precede censorings at ties.
km_censor_G_single <- function(times, full_status, tau = 24.0) {
  uniq_t <- sort(unique(times))
  surv <- numeric(length(uniq_t))
  s <- 1.0
  for (k in seq_along(uniq_t)) {
    t_k <- uniq_t[k]
    d_c <- sum(times == t_k & full_status == 0L)
    n_risk <- sum(times > t_k | (times == t_k & full_status == 0L))
    if (d_c > 0L && n_risk > 0L) {
      s <- s * (1.0 - d_c / n_risk)
    }
    surv[k] <- s
  }
  # Evaluate left-continuous G(t-) for each subject's observed time
  G_minus <- numeric(length(times))
  for (i in seq_along(times)) {
    idx <- which(uniq_t < times[i] - 1e-12)
    G_minus[i] <- if (length(idx) == 0L) 1.0 else surv[max(idx)]
  }
  idx_tau <- which(uniq_t <= tau + 1e-12)
  G_tau <- if (length(idx_tau) == 0L) 1.0 else surv[max(idx_tau)]
  # Clamp extreme tail weights at 0.05 for numerical stability (actual G(24) in TCGA ~0.67, CHCC 1.00)
  list(G_minus = pmax(G_minus, 0.05), G_tau = max(G_tau, 0.05), G_tau_raw = G_tau)
}

compute_ipcw_weights <- function(times, full_status, strata = NULL, tau = 24.0) {
  n <- length(times)
  w_i <- numeric(n)
  if (is.null(strata)) strata <- rep("ALL", n)
  for (s_val in unique(strata)) {
    ix <- which(strata == s_val)
    cw <- km_censor_G_single(times[ix], full_status[ix], tau)
    t_s <- times[ix]
    st_s <- full_status[ix]
    w_s <- ifelse((st_s != 0L) & (t_s <= tau), 1.0 / cw$G_minus,
           ifelse(t_s > tau, 1.0 / cw$G_tau, 0.0))
    w_i[ix] <- w_s
  }
  w_i
}

# --- Helper: Competing-risk IPCW td-AUC, IPCW Brier, IPA, Calibration Intercept/Slope ---
cr_ipcw_eval <- function(times, full_status, risk_prob, strata = NULL, tau = 24.0, need_calib = TRUE) {
  w_i <- compute_ipcw_weights(times, full_status, strata = strata, tau = tau)
  is_case <- (full_status == 1L) & (times <= tau)
  is_comp <- (full_status == 2L) & (times <= tau)
  is_surv <- (times > tau)
  is_ctrl <- is_comp | is_surv
  y_i <- as.numeric(is_case)

  # IPCW Brier score (Graf 1999 / Schoop 2011 competing risks)
  brier <- sum(w_i * (y_i - risk_prob)^2) / length(times)
  # Null (marginal Aalen-Johansen / IPCW prevalence) Brier for IPA
  null_p <- sum(w_i * y_i) / sum(w_i)
  brier_null <- sum(w_i * (y_i - null_p)^2) / length(times)
  ipa <- 1.0 - brier / brier_null

  # Competing-risk IPCW td-AUC (Blanche et al. 2013 Definition 1)
  w_case <- w_i[is_case]; r_case <- risk_prob[is_case]
  w_ctrl <- w_i[is_ctrl]; r_ctrl <- risk_prob[is_ctrl]
  if (length(r_case) > 0L && length(r_ctrl) > 0L) {
    diff_mat <- outer(r_case, r_ctrl, "-")
    conc_mat <- ifelse(diff_mat > 0, 1.0, ifelse(diff_mat == 0, 0.5, 0.0))
    w_mat <- outer(w_case, w_ctrl, "*")
    auc <- sum(w_mat * conc_mat) / sum(w_mat)
  } else {
    auc <- NA_real_
  }

  cal_int <- NA_real_
  cal_slope <- NA_real_
  if (isTRUE(need_calib)) {
    p_clip <- pmin(pmax(risk_prob, 1e-6), 1.0 - 1e-6)
    lp <- log(p_clip / (1.0 - p_clip))
    keep <- w_i > 0
    if (sum(keep) >= 10L && length(unique(y_i[keep])) == 2L) {
      fit_int <- tryCatch(suppressWarnings(glm(y_i[keep] ~ 1 + offset(lp[keep]), family = binomial(), weights = w_i[keep])), error = function(e) NULL)
      fit_slp <- tryCatch(suppressWarnings(glm(y_i[keep] ~ lp[keep], family = binomial(), weights = w_i[keep])), error = function(e) NULL)
      if (!is.null(fit_int)) cal_int <- as.numeric(coef(fit_int)[1])
      if (!is.null(fit_slp)) cal_slope <- as.numeric(coef(fit_slp)[2])
    }
  }

  list(
    n = length(times),
    n_cases = sum(is_case),
    n_comp = sum(is_comp),
    n_surv_tau = sum(is_surv),
    n_cens_lt_tau = sum((full_status == 0L) & (times <= tau)),
    ipcw_auc = auc,
    ipcw_brier = brier,
    brier_null = brier_null,
    ipa = ipa,
    marginal_cif24 = null_p,
    mean_pred_cif24 = mean(risk_prob),
    cal_int = cal_int,
    cal_slope = cal_slope
  )
}

# --- Helper: Exact Aalen-Johansen CIF(tau) for a subset ---
aj_cif_at <- function(times, full_status, tau = 24.0) {
  if (length(times) == 0L) return(0.0)
  tt <- pmin(times, tau)
  st <- ifelse(full_status == 1L & times <= tau, 1L,
        ifelse(full_status == 2L & times <= tau, 2L, 0L))
  if (sum(st == 1L) == 0L) return(0.0)
  if (length(times) == 1L) return(as.numeric(st[1] == 1L))
  ci <- cuminc(ftime = tt, fstatus = st, cencode = 0)
  est <- timepoints(ci, times = tau)$est
  val <- est["1 1", 1]
  if (is.na(val)) {
    v <- ci[["1 1"]]$est
    val <- v[length(v)]
  }
  as.numeric(val)
}

# --- Helper: Competing-Risk Decision-Curve Net Benefit (Vickers et al. 2008) ---
cr_net_benefit <- function(times, full_status, risk_prob, pt, tau = 24.0) {
  sel <- risk_prob >= pt
  p_pos <- mean(sel)
  if (!any(sel)) return(0.0)
  cif1 <- aj_cif_at(times[sel], full_status[sel], tau)
  p_pos * (cif1 - (1.0 - cif1) * pt / (1.0 - pt))
}

cr_dca_curve <- function(times, full_status, p0, p1, grid = DCA_GRID, tau = 24.0) {
  cif_all <- aj_cif_at(times, full_status, tau)
  lapply(grid, function(pt) {
    nb_all <- cif_all - (1.0 - cif_all) * pt / (1.0 - pt)
    nb0 <- cr_net_benefit(times, full_status, p0, pt, tau)
    nb1 <- cr_net_benefit(times, full_status, p1, pt, tau)
    list(thr = pt, all = nb_all, base = nb0, enh = nb1, delta = nb1 - nb0)
  })
}

# --- Helper: 5-bin calibration table (observed Aalen-Johansen CIF vs mean predicted CIF) ---
cr_calib_bins <- function(times, full_status, risk_prob, k = 5L, tau = 24.0) {
  qs <- quantile(risk_prob, probs = seq(0, 1, length.out = k + 1L), na.rm = TRUE)
  qs <- unique(qs)
  if (length(qs) < 3L) return(list())
  bins <- cut(risk_prob, breaks = qs, include.lowest = TRUE, labels = FALSE)
  res <- list()
  for (b in sort(unique(bins))) {
    ix <- which(bins == b)
    tt <- pmin(times[ix], tau)
    st <- ifelse(full_status[ix] == 1L & times[ix] <= tau, 1L,
          ifelse(full_status[ix] == 2L & times[ix] <= tau, 2L, 0L))
    obs_cif <- aj_cif_at(times[ix], full_status[ix], tau)
    se_cif <- NA_real_
    if (sum(st == 1L) > 0L) {
      ci <- cuminc(ftime = tt, fstatus = st, cencode = 0)
      tp <- timepoints(ci, times = tau)
      v <- tp$var["1 1", 1]
      if (is.na(v)) {
        vv <- ci[["1 1"]]$var
        v <- vv[length(vv)]
      }
      se_cif <- sqrt(max(as.numeric(v), 0.0))
    } else {
      se_cif <- 0.0
    }
    res[[length(res) + 1L]] <- list(
      bin = as.integer(b), n = length(ix),
      n_events = sum(st == 1L), n_comp = sum(st == 2L),
      pred = mean(risk_prob[ix]), obs = obs_cif,
      obs_lo = max(0.0, obs_cif - 1.96 * se_cif),
      obs_hi = min(1.0, obs_cif + 1.96 * se_cif)
    )
  }
  res
}

# --- Helper: Paired 5-fold cross-fit IPCW calibration-in-the-large intercept update ---
make_strat_folds <- function(st, K = 5L, seed = SEED) {
  set.seed(seed)
  folds <- integer(length(st))
  for (cls in sort(unique(st))) {
    ix <- which(st == cls)
    folds[ix] <- sample(rep(seq_len(K), length.out = length(ix)))
  }
  folds
}

crossfit_recal_ipcw <- function(times, full_status, p0, p1, K = 5L, seed = SEED, tau = 24.0) {
  st24 <- ifelse(full_status == 1L & times <= tau, 1L,
          ifelse(full_status == 2L & times <= tau, 2L, 0L))
  folds <- make_strat_folds(st24, K = K, seed = seed)
  w_all <- compute_ipcw_weights(times, full_status, strata = NULL, tau = tau)
  y_all <- as.numeric((full_status == 1L) & (times <= tau))
  p0_c <- pmin(pmax(p0, 1e-6), 1.0 - 1e-6)
  p1_c <- pmin(pmax(p1, 1e-6), 1.0 - 1e-6)
  lp0 <- log(p0_c / (1.0 - p0_c))
  lp1 <- log(p1_c / (1.0 - p1_c))
  r0 <- p0; r1 <- p1
  for (k in sort(unique(folds))) {
    tr <- which(folds != k & w_all > 0)
    te <- which(folds == k)
    if (length(tr) < 10L || length(unique(y_all[tr])) < 2L) next
    a0 <- as.numeric(coef(suppressWarnings(glm(y_all[tr] ~ 1 + offset(lp0[tr]), family = binomial(), weights = w_all[tr])))[1])
    a1 <- as.numeric(coef(suppressWarnings(glm(y_all[tr] ~ 1 + offset(lp1[tr]), family = binomial(), weights = w_all[tr])))[1])
    r0[te] <- 1.0 / (1.0 + exp(-(lp0[te] + a0)))
    r1[te] <- 1.0 / (1.0 + exp(-(lp1[te] + a1)))
  }
  list(p0_rec = r0, p1_rec = r1, folds = folds)
}

# --- Helper: Prepare cohort ---
prep_coh <- function(coh, vars, require_pos = TRUE) {
  x <- d[d$cohort == coh & d$sequenced == 1, ]
  x <- x[complete.cases(x[, c(vars, "rfs_m", "rec_status")]), ]
  if (isTRUE(require_pos)) {
    stopifnot(all(x$rfs_m > 0))
  } else {
    stopifnot(all(x$rfs_m >= 0))
  }
  x$full_status <- ifelse(x$rec_status == 1, 1L, ifelse(x$death_no_rec == 1, 2L, 0L))
  x$tt24 <- pmin(x$rfs_m, TAU)
  x$st24 <- ifelse(x$rec_status == 1 & x$rfs_m <= TAU, 1L,
            ifelse(x$death_no_rec == 1 & x$rfs_m <= TAU, 2L, 0L))
  # Hard assertion: known_negative (status==0 & rfs_m >= 24) or competing death (status==2)
  # Anything censored < 24 stays status==0 with rfs_m < 24 (handled by IPCW)
  stopifnot(all(!(x$st24 == 0L & x$rec_status == 1 & x$rfs_m <= TAU)))
  x
}

# --- Helper: Run bidirectional external validation for a given model pair ---
run_bidirectional <- function(ch, tc, base_vars, full_vars, truncate24 = TRUE, label = "primary") {
  stopifnot("train_cohort ∩ test_cohort must be empty!" = length(intersect(ch$patient, tc$patient)) == 0L)
  t_col <- if (truncate24) "tt24" else "rfs_m"
  s_col <- if (truncate24) "st24" else "full_status"

  f0_ch <- fit_crr_tight(ch[[t_col]], ch[[s_col]], ch[, base_vars, drop = FALSE])
  f1_ch <- fit_crr_tight(ch[[t_col]], ch[[s_col]], ch[, full_vars, drop = FALSE])
  f0_tc <- fit_crr_tight(tc[[t_col]], tc[[s_col]], tc[, base_vars, drop = FALSE])
  f1_tc <- fit_crr_tight(tc[[t_col]], tc[[s_col]], tc[, full_vars, drop = FALSE])

  # Predict strictly out-of-cohort
  p0_on_tc <- predict_cif_at(f0_ch, tc[, base_vars, drop = FALSE], TAU)
  p1_on_tc <- predict_cif_at(f1_ch, tc[, full_vars, drop = FALSE], TAU)
  p0_on_ch <- predict_cif_at(f0_tc, ch[, base_vars, drop = FALSE], TAU)
  p1_on_ch <- predict_cif_at(f1_tc, ch[, full_vars, drop = FALSE], TAU)

  # Cross-fit recalibrated (paired stratified folds inside each test cohort)
  rc_tc <- crossfit_recal_ipcw(tc$rfs_m, tc$full_status, p0_on_tc, p1_on_tc, K = 5L, seed = SEED + 101L, tau = TAU)
  rc_ch <- crossfit_recal_ipcw(ch$rfs_m, ch$full_status, p0_on_ch, p1_on_ch, K = 5L, seed = SEED + 202L, tau = TAU)

  # Evaluate directions (raw & recalibrated)
  ev_tc_raw0 <- cr_ipcw_eval(tc$rfs_m, tc$full_status, p0_on_tc, tau = TAU)
  ev_tc_raw1 <- cr_ipcw_eval(tc$rfs_m, tc$full_status, p1_on_tc, tau = TAU)
  ev_tc_rec0 <- cr_ipcw_eval(tc$rfs_m, tc$full_status, rc_tc$p0_rec, tau = TAU)
  ev_tc_rec1 <- cr_ipcw_eval(tc$rfs_m, tc$full_status, rc_tc$p1_rec, tau = TAU)

  ev_ch_raw0 <- cr_ipcw_eval(ch$rfs_m, ch$full_status, p0_on_ch, tau = TAU)
  ev_ch_raw1 <- cr_ipcw_eval(ch$rfs_m, ch$full_status, p1_on_ch, tau = TAU)
  ev_ch_rec0 <- cr_ipcw_eval(ch$rfs_m, ch$full_status, rc_ch$p0_rec, tau = TAU)
  ev_ch_rec1 <- cr_ipcw_eval(ch$rfs_m, ch$full_status, rc_ch$p1_rec, tau = TAU)

  # Pooled out-of-cohort (cohort-stratified IPCW weights G_k(t))
  all_t <- c(tc$rfs_m, ch$rfs_m)
  all_st <- c(tc$full_status, ch$full_status)
  all_coh <- c(rep("TCGA-LIHC", nrow(tc)), rep("CHCC-HBV", nrow(ch)))
  all_vi <- c(tc$vi, ch$vi)
  all_p0_raw <- c(p0_on_tc, p0_on_ch)
  all_p1_raw <- c(p1_on_tc, p1_on_ch)
  all_p0_rec <- c(rc_tc$p0_rec, rc_ch$p0_rec)
  all_p1_rec <- c(rc_tc$p1_rec, rc_ch$p1_rec)

  ev_pl_raw0 <- cr_ipcw_eval(all_t, all_st, all_p0_raw, strata = all_coh, tau = TAU)
  ev_pl_raw1 <- cr_ipcw_eval(all_t, all_st, all_p1_raw, strata = all_coh, tau = TAU)
  ev_pl_rec0 <- cr_ipcw_eval(all_t, all_st, all_p0_rec, strata = all_coh, tau = TAU)
  ev_pl_rec1 <- cr_ipcw_eval(all_t, all_st, all_p1_rec, strata = all_coh, tau = TAU)

  # Also verify pooled-G (unstratified) sensitivity
  ev_pl_unstrat0 <- cr_ipcw_eval(all_t, all_st, all_p0_raw, strata = NULL, tau = TAU)
  ev_pl_unstrat1 <- cr_ipcw_eval(all_t, all_st, all_p1_raw, strata = NULL, tau = TAU)

  # Invasion-negative subgroup (vi == 0)
  vi0 <- which(all_vi == 0)
  ev_vi0_raw0 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p0_raw[vi0], strata = all_coh[vi0], tau = TAU)
  ev_vi0_raw1 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p1_raw[vi0], strata = all_coh[vi0], tau = TAU)
  ev_vi0_rec0 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p0_rec[vi0], strata = all_coh[vi0], tau = TAU)
  ev_vi0_rec1 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p1_rec[vi0], strata = all_coh[vi0], tau = TAU)

  # DCA at key thresholds (20%, 30% [primary], 40%)
  dca_pts <- function(tt, ss, p0, p1) {
    out_d <- list()
    cif_all <- aj_cif_at(tt, ss, TAU)
    for (pt in c(0.20, 0.30, 0.40)) {
      nb0 <- cr_net_benefit(tt, ss, p0, pt, TAU)
      nb1 <- cr_net_benefit(tt, ss, p1, pt, TAU)
      nb_all <- cif_all - (1.0 - cif_all) * pt / (1.0 - pt)
      out_d[[sprintf("%.2f", pt)]] <- list(all = nb_all, base = nb0, enh = nb1, delta = nb1 - nb0)
    }
    out_d
  }

  pack_eval <- function(e0, e1, tt, ss, p0, p1) {
    list(
      n = e0$n, n_cases = e0$n_cases, n_comp = e0$n_comp,
      n_surv_tau = e0$n_surv_tau, n_cens_lt_tau = e0$n_cens_lt_tau,
      marginal_cif24 = e0$marginal_cif24,
      auc_base = e0$ipcw_auc, auc_enh = e1$ipcw_auc, d_auc = e1$ipcw_auc - e0$ipcw_auc,
      brier_base = e0$ipcw_brier, brier_enh = e1$ipcw_brier, d_brier = e1$ipcw_brier - e0$ipcw_brier,
      brier_null = e0$brier_null, ipa_base = e0$ipa, ipa_enh = e1$ipa, d_ipa = e1$ipa - e0$ipa,
      cal_int_base = e0$cal_int, cal_slope_base = e0$cal_slope,
      cal_int_enh = e1$cal_int, cal_slope_enh = e1$cal_slope,
      mean_pred_base = e0$mean_pred_cif24, mean_pred_enh = e1$mean_pred_cif24,
      nb = dca_pts(tt, ss, p0, p1)
    )
  }

  oof_df <- data.frame(
    cohort = all_coh,
    patient = c(tc$patient, ch$patient),
    rfs_m = all_t,
    full_status = all_st,
    st24 = c(tc$st24, ch$st24),
    vi = all_vi,
    prolif = c(tc$prolif, ch$prolif),
    ctnnb1_class = c(tc$ctnnb1_class, ch$ctnnb1_class),
    p0_raw = all_p0_raw, p1_raw = all_p1_raw,
    p0_rec = all_p0_rec, p1_rec = all_p1_rec,
    stringsAsFactors = FALSE
  )

  list(
    label = label,
    truncate24 = truncate24,
    epv_chcc_train = sum(ch$st24 == 1L) / length(full_vars),
    epv_tcga_train = sum(tc$st24 == 1L) / length(full_vars),
    model_chcc_base = crr_exact_table(f0_ch, base_vars),
    model_chcc_full = crr_exact_table(f1_ch, full_vars),
    model_tcga_base = crr_exact_table(f0_tc, base_vars),
    model_tcga_full = crr_exact_table(f1_tc, full_vars),
    chcc_to_tcga_raw = pack_eval(ev_tc_raw0, ev_tc_raw1, tc$rfs_m, tc$full_status, p0_on_tc, p1_on_tc),
    chcc_to_tcga_rec = pack_eval(ev_tc_rec0, ev_tc_rec1, tc$rfs_m, tc$full_status, rc_tc$p0_rec, rc_tc$p1_rec),
    tcga_to_chcc_raw = pack_eval(ev_ch_raw0, ev_ch_raw1, ch$rfs_m, ch$full_status, p0_on_ch, p1_on_ch),
    tcga_to_chcc_rec = pack_eval(ev_ch_rec0, ev_ch_rec1, ch$rfs_m, ch$full_status, rc_ch$p0_rec, rc_ch$p1_rec),
    pooled_raw = pack_eval(ev_pl_raw0, ev_pl_raw1, all_t, all_st, all_p0_raw, all_p1_raw),
    pooled_rec = pack_eval(ev_pl_rec0, ev_pl_rec1, all_t, all_st, all_p0_rec, all_p1_rec),
    pooled_raw_unstratG_audit = list(
      auc_base = ev_pl_unstrat0$ipcw_auc, auc_enh = ev_pl_unstrat1$ipcw_auc,
      d_auc = ev_pl_unstrat1$ipcw_auc - ev_pl_unstrat0$ipcw_auc,
      brier_base = ev_pl_unstrat0$ipcw_brier, brier_enh = ev_pl_unstrat1$ipcw_brier,
      d_brier = ev_pl_unstrat1$ipcw_brier - ev_pl_unstrat0$ipcw_brier
    ),
    vi_negative_raw = pack_eval(ev_vi0_raw0, ev_vi0_raw1, all_t[vi0], all_st[vi0], all_p0_raw[vi0], all_p1_raw[vi0]),
    vi_negative_rec = pack_eval(ev_vi0_rec0, ev_vi0_rec1, all_t[vi0], all_st[vi0], all_p0_rec[vi0], all_p1_rec[vi0]),
    dca_curve_pooled_raw = cr_dca_curve(all_t, all_st, all_p0_raw, all_p1_raw),
    dca_curve_pooled_rec = cr_dca_curve(all_t, all_st, all_p0_rec, all_p1_rec),
    dca_curve_chcc_to_tcga_raw = cr_dca_curve(tc$rfs_m, tc$full_status, p0_on_tc, p1_on_tc),
    dca_curve_tcga_to_chcc_raw = cr_dca_curve(ch$rfs_m, ch$full_status, p0_on_ch, p1_on_ch),
    calib_bins_pooled_raw_base = cr_calib_bins(all_t, all_st, all_p0_raw),
    calib_bins_pooled_raw_enh = cr_calib_bins(all_t, all_st, all_p1_raw),
    calib_bins_pooled_rec_base = cr_calib_bins(all_t, all_st, all_p0_rec),
    calib_bins_pooled_rec_enh = cr_calib_bins(all_t, all_st, all_p1_rec),
    calib_bins_chcc_to_tcga_base = cr_calib_bins(tc$rfs_m, tc$full_status, p0_on_tc),
    calib_bins_chcc_to_tcga_enh = cr_calib_bins(tc$rfs_m, tc$full_status, p1_on_tc),
    calib_bins_tcga_to_chcc_base = cr_calib_bins(ch$rfs_m, ch$full_status, p0_on_ch),
    calib_bins_tcga_to_chcc_enh = cr_calib_bins(ch$rfs_m, ch$full_status, p1_on_ch),
    oof_df = oof_df
  )
}

# ==============================================================================
# 1. PRIMARY BIDIRECTIONAL COMPETING-RISK EXTERNAL VALIDATION (CHCC <-> TCGA)
# ==============================================================================
base_vars <- c("non_early_stage", "vi", "logafp")
gen_vars  <- c("prolif", "ctnnb1_class")
full_vars <- c(base_vars, gen_vars)

ch <- prep_coh("CHCC-HBV", full_vars)
tc <- prep_coh("TCGA-LIHC", full_vars)

cat(sprintf("Primary CHCC-HBV: n=%d (rec=%d, comp=%d, cens<24=%d, ef>=24=%d)\n",
    nrow(ch), sum(ch$st24==1), sum(ch$st24==2), sum(ch$st24==0 & ch$rfs_m<24), sum(ch$st24==0 & ch$rfs_m>=24)))
cat(sprintf("Primary TCGA-LIHC: n=%d (rec=%d, comp=%d, cens<24=%d, ef>=24=%d)\n",
    nrow(tc), sum(tc$st24==1), sum(tc$st24==2), sum(tc$st24==0 & tc$rfs_m<24), sum(tc$st24==0 & tc$rfs_m>=24)))

primary <- run_bidirectional(ch, tc, base_vars, full_vars, truncate24 = TRUE, label = "primary_bidirectional_5param")
write.csv(primary$oof_df, file.path(res_dir, "bidirectional_oof.csv"), row.names = FALSE)
primary$oof_df <- NULL

# ==============================================================================
# 2. 2,000-REPLICATE COHORT-STRATIFIED END-TO-END BOOTSTRAP (REFITS FINE-GRAY)
# ==============================================================================
cat("Running 2,000-replicate cohort-stratified full-pipeline Fine-Gray bootstrap...\n")
t0 <- proc.time()
set.seed(SEED)

strat_resample <- function(st) {
  unlist(lapply(sort(unique(st)), function(cls) {
    ix <- which(st == cls)
    sample(ix, length(ix), replace = TRUE)
  }), use.names = FALSE)
}

boot_store <- list(
  d_auc_tc = numeric(NBOOT), d_br_tc = numeric(NBOOT),
  d_auc_ch = numeric(NBOOT), d_br_ch = numeric(NBOOT),
  d_auc_pl_raw = numeric(NBOOT), d_br_pl_raw = numeric(NBOOT),
  d_auc_pl_rec = numeric(NBOOT), d_br_pl_rec = numeric(NBOOT),
  d_auc_vi0_raw = numeric(NBOOT), d_br_vi0_raw = numeric(NBOOT),
  d_nb20_tc = numeric(NBOOT), d_nb30_tc = numeric(NBOOT), d_nb40_tc = numeric(NBOOT),
  d_nb20_ch = numeric(NBOOT), d_nb30_ch = numeric(NBOOT), d_nb40_ch = numeric(NBOOT),
  d_nb20_pl = numeric(NBOOT), d_nb30_pl = numeric(NBOOT), d_nb40_pl = numeric(NBOOT),
  d_nb20_pl_rec = numeric(NBOOT), d_nb30_pl_rec = numeric(NBOOT), d_nb40_pl_rec = numeric(NBOOT),
  d_nb30_vi0 = numeric(NBOOT)
)
for (nm in names(boot_store)) boot_store[[nm]][] <- NA_real_

X0_ch <- as.matrix(ch[, base_vars]); X1_ch <- as.matrix(ch[, full_vars])
X0_tc <- as.matrix(tc[, base_vars]); X1_tc <- as.matrix(tc[, full_vars])

n_ok <- 0L
n_err <- 0L
for (b in seq_len(NBOOT)) {
  ix_ch <- strat_resample(ch$st24)
  ix_tc <- strat_resample(tc$st24)
  ok <- tryCatch({
    f0_c <- crr(ch$tt24[ix_ch], ch$st24[ix_ch], X0_ch[ix_ch, , drop = FALSE], gtol = 1e-8, maxiter = 60)
    f1_c <- crr(ch$tt24[ix_ch], ch$st24[ix_ch], X1_ch[ix_ch, , drop = FALSE], gtol = 1e-8, maxiter = 60)
    f0_t <- crr(tc$tt24[ix_tc], tc$st24[ix_tc], X0_tc[ix_tc, , drop = FALSE], gtol = 1e-8, maxiter = 60)
    f1_t <- crr(tc$tt24[ix_tc], tc$st24[ix_tc], X1_tc[ix_tc, , drop = FALSE], gtol = 1e-8, maxiter = 60)
    if (!isTRUE(f0_c$converged) || !isTRUE(f1_c$converged) || !isTRUE(f0_t$converged) || !isTRUE(f1_t$converged)) {
      FALSE
    } else {
      p0_tc <- predict_cif_at(f0_c, X0_tc[ix_tc, , drop = FALSE], TAU)
      p1_tc <- predict_cif_at(f1_c, X1_tc[ix_tc, , drop = FALSE], TAU)
      p0_ch <- predict_cif_at(f0_t, X0_ch[ix_ch, , drop = FALSE], TAU)
      p1_ch <- predict_cif_at(f1_t, X1_ch[ix_ch, , drop = FALSE], TAU)

      t_tc <- tc$rfs_m[ix_tc]; st_tc <- tc$full_status[ix_tc]
      t_ch <- ch$rfs_m[ix_ch]; st_ch <- ch$full_status[ix_ch]

      e0_tc <- cr_ipcw_eval(t_tc, st_tc, p0_tc, tau = TAU, need_calib = FALSE)
      e1_tc <- cr_ipcw_eval(t_tc, st_tc, p1_tc, tau = TAU, need_calib = FALSE)
      e0_ch <- cr_ipcw_eval(t_ch, st_ch, p0_ch, tau = TAU, need_calib = FALSE)
      e1_ch <- cr_ipcw_eval(t_ch, st_ch, p1_ch, tau = TAU, need_calib = FALSE)

      all_t <- c(t_tc, t_ch); all_st <- c(st_tc, st_ch)
      all_coh <- c(rep("TCGA-LIHC", length(t_tc)), rep("CHCC-HBV", length(t_ch)))
      all_p0 <- c(p0_tc, p0_ch); all_p1 <- c(p1_tc, p1_ch)
      e0_pl <- cr_ipcw_eval(all_t, all_st, all_p0, strata = all_coh, tau = TAU, need_calib = FALSE)
      e1_pl <- cr_ipcw_eval(all_t, all_st, all_p1, strata = all_coh, tau = TAU, need_calib = FALSE)

      rc_tc_b <- crossfit_recal_ipcw(t_tc, st_tc, p0_tc, p1_tc, K = 5L, seed = SEED + b * 2L, tau = TAU)
      rc_ch_b <- crossfit_recal_ipcw(t_ch, st_ch, p0_ch, p1_ch, K = 5L, seed = SEED + b * 2L + 1L, tau = TAU)
      all_p0_r <- c(rc_tc_b$p0_rec, rc_ch_b$p0_rec); all_p1_r <- c(rc_tc_b$p1_rec, rc_ch_b$p1_rec)
      e0_plr <- cr_ipcw_eval(all_t, all_st, all_p0_r, strata = all_coh, tau = TAU, need_calib = FALSE)
      e1_plr <- cr_ipcw_eval(all_t, all_st, all_p1_r, strata = all_coh, tau = TAU, need_calib = FALSE)

      all_vi <- c(tc$vi[ix_tc], ch$vi[ix_ch])
      vi0 <- which(all_vi == 0)
      e0_vi0 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p0[vi0], strata = all_coh[vi0], tau = TAU, need_calib = FALSE)
      e1_vi0 <- cr_ipcw_eval(all_t[vi0], all_st[vi0], all_p1[vi0], strata = all_coh[vi0], tau = TAU, need_calib = FALSE)

      boot_store$d_auc_tc[b] <- e1_tc$ipcw_auc - e0_tc$ipcw_auc
      boot_store$d_br_tc[b]  <- e1_tc$ipcw_brier - e0_tc$ipcw_brier
      boot_store$d_auc_ch[b] <- e1_ch$ipcw_auc - e0_ch$ipcw_auc
      boot_store$d_br_ch[b]  <- e1_ch$ipcw_brier - e0_ch$ipcw_brier
      boot_store$d_auc_pl_raw[b] <- e1_pl$ipcw_auc - e0_pl$ipcw_auc
      boot_store$d_br_pl_raw[b]  <- e1_pl$ipcw_brier - e0_pl$ipcw_brier
      boot_store$d_auc_pl_rec[b] <- e1_plr$ipcw_auc - e0_plr$ipcw_auc
      boot_store$d_br_pl_rec[b]  <- e1_plr$ipcw_brier - e0_plr$ipcw_brier
      boot_store$d_auc_vi0_raw[b] <- e1_vi0$ipcw_auc - e0_vi0$ipcw_auc
      boot_store$d_br_vi0_raw[b]  <- e1_vi0$ipcw_brier - e0_vi0$ipcw_brier

      boot_store$d_nb20_tc[b] <- cr_net_benefit(t_tc, st_tc, p1_tc, 0.20, TAU) - cr_net_benefit(t_tc, st_tc, p0_tc, 0.20, TAU)
      boot_store$d_nb30_tc[b] <- cr_net_benefit(t_tc, st_tc, p1_tc, 0.30, TAU) - cr_net_benefit(t_tc, st_tc, p0_tc, 0.30, TAU)
      boot_store$d_nb40_tc[b] <- cr_net_benefit(t_tc, st_tc, p1_tc, 0.40, TAU) - cr_net_benefit(t_tc, st_tc, p0_tc, 0.40, TAU)
      boot_store$d_nb20_ch[b] <- cr_net_benefit(t_ch, st_ch, p1_ch, 0.20, TAU) - cr_net_benefit(t_ch, st_ch, p0_ch, 0.20, TAU)
      boot_store$d_nb30_ch[b] <- cr_net_benefit(t_ch, st_ch, p1_ch, 0.30, TAU) - cr_net_benefit(t_ch, st_ch, p0_ch, 0.30, TAU)
      boot_store$d_nb40_ch[b] <- cr_net_benefit(t_ch, st_ch, p1_ch, 0.40, TAU) - cr_net_benefit(t_ch, st_ch, p0_ch, 0.40, TAU)
      boot_store$d_nb20_pl[b] <- cr_net_benefit(all_t, all_st, all_p1, 0.20, TAU) - cr_net_benefit(all_t, all_st, all_p0, 0.20, TAU)
      boot_store$d_nb30_pl[b] <- cr_net_benefit(all_t, all_st, all_p1, 0.30, TAU) - cr_net_benefit(all_t, all_st, all_p0, 0.30, TAU)
      boot_store$d_nb40_pl[b] <- cr_net_benefit(all_t, all_st, all_p1, 0.40, TAU) - cr_net_benefit(all_t, all_st, all_p0, 0.40, TAU)
      boot_store$d_nb20_pl_rec[b] <- cr_net_benefit(all_t, all_st, all_p1_r, 0.20, TAU) - cr_net_benefit(all_t, all_st, all_p0_r, 0.20, TAU)
      boot_store$d_nb30_pl_rec[b] <- cr_net_benefit(all_t, all_st, all_p1_r, 0.30, TAU) - cr_net_benefit(all_t, all_st, all_p0_r, 0.30, TAU)
      boot_store$d_nb40_pl_rec[b] <- cr_net_benefit(all_t, all_st, all_p1_r, 0.40, TAU) - cr_net_benefit(all_t, all_st, all_p0_r, 0.40, TAU)
      boot_store$d_nb30_vi0[b] <- cr_net_benefit(all_t[vi0], all_st[vi0], all_p1[vi0], 0.30, TAU) - cr_net_benefit(all_t[vi0], all_st[vi0], all_p0[vi0], 0.30, TAU)
      TRUE
    }
  }, error = function(e) {
    n_err <<- n_err + 1L
    if (n_err <= 5L) cat(sprintf("  [Boot err %d at b=%d]: %s\n", n_err, b, conditionMessage(e)))
    FALSE
  })
  if (isTRUE(ok)) n_ok <- n_ok + 1L
  if (b %% 500L == 0L) cat(sprintf("  Bootstrap %d/%d completed (retained=%d, errors=%d, elapsed=%.1fs)\n", b, NBOOT, n_ok, n_err, (proc.time() - t0)[["elapsed"]]))
}

summ_boot <- function(v) {
  v <- v[is.finite(v)]
  qs <- as.numeric(quantile(v, probs = c(0.025, 0.975), names = FALSE))
  # Exact two-sided bootstrap p-value testing H0: delta == 0
  p_two <- 2.0 * min((sum(v <= 0) + 1.0) / (length(v) + 1.0), (sum(v >= 0) + 1.0) / (length(v) + 1.0))
  p_two <- min(1.0, p_two)
  list(n = length(v), lo = qs[1], hi = qs[2], mean = mean(v), sd = sd(v), p_two_sided = p_two)
}
boot_summary <- lapply(boot_store, summ_boot)
boot_summary$n_requested <- NBOOT
boot_summary$n_retained <- n_ok

# ==============================================================================
# 3. PRE-SPECIFIED COMPETING-RISK SENSITIVITIES (ALL BIDIRECTIONAL / EXACT WALD)
# ==============================================================================
sens <- list()

# S1: Full-horizon untruncated Fine-Gray evaluated at 24m
s_untrunc <- run_bidirectional(ch, tc, base_vars, full_vars, truncate24 = FALSE, label = "untruncated_full_horizon")
s_untrunc$oof_df <- NULL
sens$untruncated_full_horizon <- s_untrunc

# S2: Narrow TP53/RB1 specification (4 parameters, min EPV = 17.0)
s_tr <- run_bidirectional(ch, tc, base_vars, c(base_vars, "tp53_rb1"), truncate24 = TRUE, label = "narrow_tp53_rb1")
s_tr$oof_df <- NULL
sens$narrow_tp53_rb1 <- s_tr

# S3: 5-gene individual vector (8 parameters)
five_genes <- c("TP53", "RB1", "AXIN1", "ARID1A", "CTNNB1")
ch5 <- prep_coh("CHCC-HBV", c(base_vars, five_genes))
tc5 <- prep_coh("TCGA-LIHC", c(base_vars, five_genes))
s_5g <- run_bidirectional(ch5, tc5, base_vars, c(base_vars, five_genes), truncate24 = TRUE, label = "five_gene_vector")
s_5g$oof_df <- NULL
sens$five_gene_vector <- s_5g

# S4: TCGA Pure-HCC Surgical Resection restriction (exclude 4 mixed 8180/3 + 1 transplant -> n=218)
tc_pure <- tc[tc$tcga_pure_hcc_resection == 1, ]
s_pure <- run_bidirectional(ch, tc_pure, base_vars, full_vars, truncate24 = TRUE, label = "tcga_pure_hcc_resection")
s_pure$oof_df <- NULL
s_pure$n_tcga_excluded <- nrow(tc) - nrow(tc_pure)
s_pure$n_tcga_mixed <- sum(tc$tcga_mixed_histology == 1)
s_pure$n_tcga_transplant <- sum(tc$tcga_transplant == 1)
sens$tcga_pure_hcc_resection <- s_pure

# S5: TCGA Microvascular-only restriction (exclude Macro vascular invasion)
tc_micro <- tc[tc$mvi_grade %in% c("Absent", "Micro"), ]
s_micro <- run_bidirectional(ch, tc_micro, base_vars, full_vars, truncate24 = TRUE, label = "tcga_microvascular_only")
s_micro$oof_df <- NULL
s_micro$n_tcga_macro_excluded <- nrow(tc) - nrow(tc_micro)
sens$tcga_microvascular_only <- s_micro

# Quick 500-rep bootstrap CIs for sensitivities (S2, S3, S4, S5)
quick_boot_dauc <- function(ch_d, tc_d, bv, fv, B = 500L, seed_off = 500L) {
  set.seed(SEED + seed_off)
  X0c <- as.matrix(ch_d[, bv]); X1c <- as.matrix(ch_d[, fv])
  X0t <- as.matrix(tc_d[, bv]); X1t <- as.matrix(tc_d[, fv])
  da_pl <- numeric(B); db_pl <- numeric(B)
  da_pl[] <- NA_real_; db_pl[] <- NA_real_
  for (b in seq_len(B)) {
    ic <- strat_resample(ch_d$st24); it <- strat_resample(tc_d$st24)
    tryCatch({
      f0c <- crr(ch_d$tt24[ic], ch_d$st24[ic], X0c[ic, , drop=FALSE], gtol=1e-7, maxiter=50)
      f1c <- crr(ch_d$tt24[ic], ch_d$st24[ic], X1c[ic, , drop=FALSE], gtol=1e-7, maxiter=50)
      f0t <- crr(tc_d$tt24[it], tc_d$st24[it], X0t[it, , drop=FALSE], gtol=1e-7, maxiter=50)
      f1t <- crr(tc_d$tt24[it], tc_d$st24[it], X1t[it, , drop=FALSE], gtol=1e-7, maxiter=50)
      if (!all(c(f0c$converged, f1c$converged, f0t$converged, f1t$converged))) next
      p0t <- predict_cif_at(f0c, X0t[it, , drop=FALSE], TAU); p1t <- predict_cif_at(f1c, X1t[it, , drop=FALSE], TAU)
      p0c <- predict_cif_at(f0t, X0c[ic, , drop=FALSE], TAU); p1c <- predict_cif_at(f1t, X1c[ic, , drop=FALSE], TAU)
      at <- c(tc_d$rfs_m[it], ch_d$rfs_m[ic]); ast <- c(tc_d$full_status[it], ch_d$full_status[ic])
      ac <- c(rep("TCGA-LIHC", length(it)), rep("CHCC-HBV", length(ic)))
      e0 <- cr_ipcw_eval(at, ast, c(p0t, p0c), strata = ac, tau = TAU, need_calib = FALSE)
      e1 <- cr_ipcw_eval(at, ast, c(p1t, p1c), strata = ac, tau = TAU, need_calib = FALSE)
      da_pl[b] <- e1$ipcw_auc - e0$ipcw_auc
      db_pl[b] <- e1$ipcw_brier - e0$ipcw_brier
    }, error = function(e) NULL)
  }
  list(d_auc = summ_boot(da_pl), d_brier = summ_boot(db_pl))
}

sens$narrow_tp53_rb1$boot_pooled_raw <- quick_boot_dauc(ch, tc, base_vars, c(base_vars, "tp53_rb1"), 500L, 501L)
sens$five_gene_vector$boot_pooled_raw <- quick_boot_dauc(ch5, tc5, base_vars, c(base_vars, five_genes), 500L, 502L)
sens$tcga_pure_hcc_resection$boot_pooled_raw <- quick_boot_dauc(ch, tc_pure, base_vars, full_vars, 500L, 503L)
sens$tcga_microvascular_only$boot_pooled_raw <- quick_boot_dauc(ch, tc_micro, base_vars, full_vars, 500L, 504L)

# ==============================================================================
# 4. AALEN-JOHANSEN CIF CURVES BY VASCULAR INVASION x PROLIFERATIVE (CHCC & TCGA)
# ==============================================================================
aj_curves <- list()
for (coh in c("CHCC-HBV", "TCGA-LIHC")) {
  # Evaluate both on complete primary cohort AND all VI-annotated dated patients
  for (mode_nm in c("primary_cc", "all_vi_dated")) {
    if (mode_nm == "primary_cc") {
      xa <- if (coh == "CHCC-HBV") ch else tc
    } else {
      xa <- prep_coh(coh, c("vi", "prolif"), require_pos = FALSE)
    }
    neg_lab <- if (coh == "CHCC-HBV") "Thrombus-negative" else "No vascular invasion"
    pos_lab <- if (coh == "CHCC-HBV") "Thrombus-positive" else "Vascular invasion"
    grp <- ifelse(xa$vi == 1, pos_lab,
           ifelse(xa$prolif == 1, paste0(neg_lab, ", proliferative"), paste0(neg_lab, ", other")))
    ci_m0 <- cuminc(ftime = xa$tt24, fstatus = xa$st24, group = grp, cencode = 0)
    tp_m0 <- timepoints(ci_m0, times = c(6, 12, 18, 23.99))
    curves <- list()
    for (nm in names(ci_m0)) {
      if (grepl(" 1$", nm)) {
        lbl <- sub(" 1$", "", nm)
        c24 <- tp_m0$est[nm, 4]
        v24 <- tp_m0$var[nm, 4]
        if (is.na(c24)) { c24 <- tail(ci_m0[[nm]]$est, 1); v24 <- tail(ci_m0[[nm]]$var, 1) }
        c12 <- tp_m0$est[nm, 2]
        if (is.na(c12)) { c12 <- tail(ci_m0[[nm]]$est[ci_m0[[nm]]$time <= 12], 1) }
        curves[[lbl]] <- list(
          t = as.numeric(ci_m0[[nm]]$time),
          cif = as.numeric(ci_m0[[nm]]$est),
          var = as.numeric(ci_m0[[nm]]$var),
          n = sum(grp == lbl),
          events24 = sum(grp == lbl & xa$st24 == 1L),
          comp_deaths24 = sum(grp == lbl & xa$st24 == 2L),
          cif12 = as.numeric(c12),
          cif24 = as.numeric(c24),
          cif24_se = sqrt(max(as.numeric(v24), 0.0)),
          cif24_lo = max(0.0, as.numeric(c24) - 1.96 * sqrt(max(as.numeric(v24), 0.0))),
          cif24_hi = min(1.0, as.numeric(c24) + 1.96 * sqrt(max(as.numeric(v24), 0.0)))
        )
      }
    }
    idx_neg <- grp != pos_lab
    ci_pair <- cuminc(ftime = xa$tt24[idx_neg], fstatus = xa$st24[idx_neg], group = grp[idx_neg], cencode = 0)
    # Also archetype overall Gray test
    ci_arch <- cuminc(ftime = xa$tt24, fstatus = xa$st24, group = xa$archetype, cencode = 0)
    aj_curves[[paste0(coh, "_", mode_nm)]] <- list(
      cohort = coh, mode = mode_nm, n_total = nrow(xa),
      events24 = sum(xa$st24 == 1L), comp_deaths24 = sum(xa$st24 == 2L),
      gray_test_3grp_p = unname(as.numeric(ci_m0$Tests[1, 2])),
      gray_test_neg_pair_p = unname(as.numeric(ci_pair$Tests[1, 2])),
      gray_test_archetype_p = unname(as.numeric(ci_arch$Tests[1, 2])),
      curves = curves
    )
  }
}

# ==============================================================================
# 5. AMC-KOREA HETEROGENEOUS-BASELINE COMPETING-RISK SENSITIVITY (n = 231)
# ==============================================================================
amc_base <- c("age", "cirrhosis", "grade_high")
amc_full <- c(amc_base, gen_vars)
amc <- prep_coh("AMC-Korea", amc_full)
f0_amc <- fit_crr_tight(amc$tt24, amc$st24, amc[, amc_base])
f1_amc <- fit_crr_tight(amc$tt24, amc$st24, amc[, amc_full])
f_tr_amc <- fit_crr_tight(amc$tt24, amc$st24, amc[, c(amc_base, "tp53_rb1")])
f_rb1_amc <- fit_crr_tight(amc$tt24, amc$st24, amc[, c(amc_base, "RB1")])

# Paired 10-repeat 5-fold stratified CV out-of-fold CIF in AMC-Korea
n_reps <- 10L
p0_amc_oof <- numeric(nrow(amc)); p1_amc_oof <- numeric(nrow(amc))
for (r in seq_len(n_reps)) {
  fld <- make_strat_folds(amc$st24, K = 5L, seed = SEED + 900L + r)
  pr0 <- numeric(nrow(amc)); pr1 <- numeric(nrow(amc))
  for (k in 1:5) {
    tr <- which(fld != k); te <- which(fld == k)
    g0 <- fit_crr_tight(amc$tt24[tr], amc$st24[tr], amc[tr, amc_base])
    g1 <- fit_crr_tight(amc$tt24[tr], amc$st24[tr], amc[tr, amc_full])
    pr0[te] <- predict_cif_at(g0, amc[te, amc_base], TAU)
    pr1[te] <- predict_cif_at(g1, amc[te, amc_full], TAU)
  }
  p0_amc_oof <- p0_amc_oof + pr0 / n_reps
  p1_amc_oof <- p1_amc_oof + pr1 / n_reps
}
ev_amc0 <- cr_ipcw_eval(amc$rfs_m, amc$full_status, p0_amc_oof, tau = TAU)
ev_amc1 <- cr_ipcw_eval(amc$rfs_m, amc$full_status, p1_amc_oof, tau = TAU)
# Bootstrap OOF AMC delta AUC / Brier (500 reps)
set.seed(SEED + 999L)
amc_b_auc <- numeric(500L); amc_b_br <- numeric(500L)
for (b in 1:500) {
  ix <- strat_resample(amc$st24)
  e0b <- cr_ipcw_eval(amc$rfs_m[ix], amc$full_status[ix], p0_amc_oof[ix], tau = TAU)
  e1b <- cr_ipcw_eval(amc$rfs_m[ix], amc$full_status[ix], p1_amc_oof[ix], tau = TAU)
  amc_b_auc[b] <- e1b$ipcw_auc - e0b$ipcw_auc
  amc_b_br[b]  <- e1b$ipcw_brier - e0b$ipcw_brier
}
ci_amc_arch <- cuminc(ftime = amc$tt24, fstatus = amc$st24, group = amc$archetype, cencode = 0)
amc_res <- list(
  n = nrow(amc), n_cases = sum(amc$st24 == 1L), n_comp = sum(amc$st24 == 2L),
  n_cens_lt24 = sum(amc$st24 == 0L & amc$rfs_m < TAU),
  n_ef_ge24 = sum(amc$st24 == 0L & amc$rfs_m >= TAU),
  model_base = crr_exact_table(f0_amc, amc_base),
  model_full = crr_exact_table(f1_amc, amc_full),
  model_tp53_rb1 = crr_exact_table(f_tr_amc, c(amc_base, "tp53_rb1")),
  model_rb1 = crr_exact_table(f_rb1_amc, c(amc_base, "RB1")),
  gray_test_archetype_p = unname(as.numeric(ci_amc_arch$Tests[1, 2])),
  oof_cv = list(
    auc_base = ev_amc0$ipcw_auc, auc_enh = ev_amc1$ipcw_auc,
    d_auc = ev_amc1$ipcw_auc - ev_amc0$ipcw_auc,
    d_auc_boot = summ_boot(amc_b_auc),
    brier_base = ev_amc0$ipcw_brier, brier_enh = ev_amc1$ipcw_brier,
    d_brier = ev_amc1$ipcw_brier - ev_amc0$ipcw_brier,
    d_brier_boot = summ_boot(amc_b_br),
    cal_int_base = ev_amc0$cal_int, cal_slope_base = ev_amc0$cal_slope,
    cal_int_enh = ev_amc1$cal_int, cal_slope_enh = ev_amc1$cal_slope,
    nb30_base = cr_net_benefit(amc$rfs_m, amc$full_status, p0_amc_oof, 0.30, TAU),
    nb30_enh = cr_net_benefit(amc$rfs_m, amc$full_status, p1_amc_oof, 0.30, TAU)
  )
)

# ==============================================================================
# 6. RANDOM-EFFECTS META-ANALYSIS OF FINE-GRAY sHR (CHCC-HBV + TCGA-LIHC)
# ==============================================================================
dl_meta_r <- function(betas, ses) {
  w <- 1.0 / (ses^2)
  fe <- sum(w * betas) / sum(w)
  qv <- sum(w * (betas - fe)^2)
  df <- length(betas) - 1L
  tau2 <- if (df > 0L) max(0.0, (qv - df) / (sum(w) - sum(w^2) / sum(w))) else 0.0
  wr <- 1.0 / (ses^2 + tau2)
  re <- sum(wr * betas) / sum(wr)
  sre <- sqrt(1.0 / sum(wr))
  i2 <- if (qv > 0) max(0.0, (qv - df) / qv) else 0.0
  list(
    beta = re, se = sre, shr = exp(re),
    lo = exp(re - qnorm(0.975) * sre), hi = exp(re + qnorm(0.975) * sre),
    p = 2.0 * pnorm(-abs(re / sre)), i2 = i2, q_p = if (df > 0L) pchisq(qv, df, lower.tail = FALSE) else 1.0
  )
}
fg_meta <- list()
for (v in full_vars) {
  b1 <- primary$model_chcc_full[[v]]$beta; s1 <- primary$model_chcc_full[[v]]$se
  b2 <- primary$model_tcga_full[[v]]$beta; s2 <- primary$model_tcga_full[[v]]$se
  fg_meta[[v]] <- dl_meta_r(c(b1, b2), c(s1, s2))
}
fg_meta[["tp53_rb1"]] <- dl_meta_r(
  c(sens$narrow_tp53_rb1$model_chcc_full$tp53_rb1$beta, sens$narrow_tp53_rb1$model_tcga_full$tp53_rb1$beta),
  c(sens$narrow_tp53_rb1$model_chcc_full$tp53_rb1$se,   sens$narrow_tp53_rb1$model_tcga_full$tp53_rb1$se)
)

# ==============================================================================
# 7. EXPORT WITH FULL DOUBLE PRECISION (digits = NA)
# ==============================================================================
out_all <- list(
  engine = paste0("R ", R.version$major, ".", R.version$minor, " (cmprsk ", as.character(packageVersion("cmprsk")), ", survival ", as.character(packageVersion("survival")), ")"),
  seed = SEED,
  tau_months = TAU,
  assertions = list(
    clca_undated_df_in_er24 = clca_bug_n,
    train_test_disjoint = TRUE,
    exact_wald_p_no_summary_preround = TRUE
  ),
  primary_bidirectional = primary,
  bootstrap_2000 = boot_summary,
  fine_gray_shr_meta = fg_meta,
  sensitivities = sens,
  aalen_johansen_curves = aj_curves,
  amc_sensitivity = amc_res
)

write_json(out_all, file.path(res_dir, "r_competing_risk_master.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = NA, na = "null")
sink(file.path(ver_dir, "r_session_info.txt")); print(sessionInfo()); sink()
cat(sprintf("DONE! R competing-risk engine finished in %.1fs\n", (proc.time() - t0)[["elapsed"]]))
