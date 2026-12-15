#!/usr/bin/env Rscript
# Stage 1d - Fine-Gray competing-risk models (early recurrence <=24 months vs non-recurrence death)
# plus Aalen-Johansen cumulative incidence curves by M0/VI x genomic archetype.
suppressPackageStartupMessages({library(cmprsk); library(jsonlite)})
cargs <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", cargs[grep("--file=", cargs)])))
res_dir <- file.path(dirname(here), "03_results")
d <- read.csv(file.path(res_dir, "analysis_dataset.csv"), stringsAsFactors = FALSE)

predict_cif_at <- function(fit, covmat, tau = 24) {
  covmat <- as.matrix(covmat)
  if (nrow(covmat) == 0) return(numeric(0))
  pr <- predict(fit, cov1 = covmat)
  times <- pr[, 1]
  idx <- which(times <= tau + 1e-6)
  if (length(idx) == 0) return(rep(NA_real_, nrow(covmat)))
  as.numeric(pr[max(idx), -1, drop = TRUE])
}

make_folds <- function(y, K = 5, seed = 20261211) {
  set.seed(seed)
  y <- as.integer(y)
  folds <- integer(length(y))
  for (cls in sort(unique(y))) {
    ix <- which(y == cls)
    folds[ix] <- sample(rep(seq_len(K), length.out = length(ix)))
  }
  folds
}

out <- list()
oof_rows <- list()
specs <- list(
  "CHCC-HBV"  = c("non_early_stage", "vi", "logafp"),
  "TCGA-LIHC" = c("non_early_stage", "vi", "logafp"),
  "AMC-Korea" = c("age", "cirrhosis", "grade_high")
)

for (coh in names(specs)) {
  x <- d[d$cohort == coh & d$sequenced == 1, ]
  base <- specs[[coh]]
  vars <- c(base, "prolif", "ctnnb1_class")
  x <- x[complete.cases(x[, c(vars, "rfs_m", "rec_status")]), ]
  tt <- pmin(x$rfs_m, 24)
  st <- ifelse(x$rec_status == 1 & x$rfs_m <= 24, 1,
        ifelse(x$death_no_rec == 1 & x$rfs_m <= 24, 2, 0))
  cv <- as.matrix(x[, vars])
  fit <- crr(tt, st, cv)
  s <- summary(fit)$coef
  ci <- summary(fit)$conf.int

  # Also fit narrow TP53/RB1 specification
  vars_tr <- c(base, "tp53_rb1")
  fit_tr <- crr(tt, st, as.matrix(x[, vars_tr]))
  s_tr <- summary(fit_tr)$coef
  ci_tr <- summary(fit_tr)$conf.int

  # Aalen-Johansen CIF by genomic archetype
  ci24 <- cuminc(ftime = tt, fstatus = st, group = x$archetype, cencode = 0)
  gtest <- ci24$Tests
  est <- timepoints(ci24, times = c(12, 23.99))$est

  entry <- list(
    n = nrow(x),
    n_er24_events = sum(st == 1),
    n_competing_deaths = sum(st == 2),
    covariates = vars,
    shr = setNames(as.list(round(ci[, 1], 6)), vars),
    shr_lo = setNames(as.list(round(ci[, 3], 6)), vars),
    shr_hi = setNames(as.list(round(ci[, 4], 6)), vars),
    p = setNames(as.list(signif(s[, 5], 6)), vars),
    beta = setNames(as.list(round(s[, 1], 6)), vars),
    se = setNames(as.list(round(s[, 3], 6)), vars),
    tp53_rb1_shr = round(ci_tr["tp53_rb1", 1], 6),
    tp53_rb1_lo = round(ci_tr["tp53_rb1", 3], 6),
    tp53_rb1_hi = round(ci_tr["tp53_rb1", 4], 6),
    tp53_rb1_p = signif(s_tr["tp53_rb1", 5], 6),
    gray_test_p_recurrence = unname(signif(gtest[1, 2], 6)),
    cif = lapply(split(as.data.frame(est), rownames(est)), function(r) as.numeric(r)),
    cif_rows = rownames(est)
  )

  # Out-of-fold 24-month cumulative incidence from Fine-Gray models.
  # Folds are stratified on the 24-month recurrence indicator.
  folds <- make_folds(as.integer(st == 1), K = 5, seed = 20261211)
  cif0 <- rep(NA_real_, nrow(x))
  cif1 <- rep(NA_real_, nrow(x))
  for (k in sort(unique(folds))) {
    te <- which(folds == k)
    tr <- which(folds != k)
    if (length(te) < 5 || sum(st[tr] == 1) < 8) next
    ok0 <- tryCatch({
      f0 <- crr(tt[tr], st[tr], as.matrix(x[tr, base, drop = FALSE]))
      cif0[te] <- predict_cif_at(f0, x[te, base, drop = FALSE], 24)
      TRUE
    }, error = function(e) FALSE)
    ok1 <- tryCatch({
      f1 <- crr(tt[tr], st[tr], as.matrix(x[tr, vars, drop = FALSE]))
      cif1[te] <- predict_cif_at(f1, x[te, vars, drop = FALSE], 24)
      TRUE
    }, error = function(e) FALSE)
    if (!isTRUE(ok0) || !isTRUE(ok1)) {
      cif0[te] <- NA_real_
      cif1[te] <- NA_real_
    }
  }
  oof_rows[[coh]] <- data.frame(
    cohort = coh,
    patient = x$patient,
    time = x$rfs_m,
    status = st,
    cif_base = cif0,
    cif_enh = cif1,
    stringsAsFactors = FALSE
  )
  entry$oof_n <- sum(is.finite(cif0) & is.finite(cif1))

  # Aalen-Johansen CIF by vascular status and archetype.
  # CHCC-HBV vascular status is tumor thrombus, not histologic M0.
  # TCGA "no vascular invasion" is the recorded Absent/None field, not graded M0/M1/M2.
  if (coh %in% c("CHCC-HBV", "TCGA-LIHC")) {
    xa <- d[d$cohort == coh & d$sequenced == 1, ]
    xa <- xa[complete.cases(xa[, c("vi", "prolif", "rfs_m", "rec_status")]), ]
    tta <- pmin(xa$rfs_m, 24)
    sta <- ifelse(xa$rec_status == 1 & xa$rfs_m <= 24, 1,
           ifelse(xa$death_no_rec == 1 & xa$rfs_m <= 24, 2, 0))
    neg_lab <- if (coh == "CHCC-HBV") "Thrombus-negative" else "No vascular invasion"
    pos_lab <- if (coh == "CHCC-HBV") "Thrombus-positive" else "Vascular invasion"
    grp <- ifelse(xa$vi == 1, pos_lab,
           ifelse(xa$prolif == 1, paste0(neg_lab, ", proliferative"), paste0(neg_lab, ", other")))
    ci_m0 <- cuminc(ftime = tta, fstatus = sta, group = grp, cencode = 0)
    est_m0 <- timepoints(ci_m0, times = c(6, 12, 18, 23.99))$est
    curves <- list()
    for (nm in names(ci_m0)) {
      if (grepl(" 1$", nm)) {
        lbl <- sub(" 1$", "", nm)
        curves[[lbl]] <- list(
          t = as.numeric(ci_m0[[nm]]$time),
          cif = as.numeric(ci_m0[[nm]]$est),
          var = as.numeric(ci_m0[[nm]]$var),
          n = sum(grp == lbl),
          events24 = sum(grp == lbl & sta == 1),
          comp_deaths24 = sum(grp == lbl & sta == 2),
          cif12 = unname(est_m0[nm, 2]),
          cif24 = unname(est_m0[nm, 4])
        )
      }
    }
    # Pairwise Gray test within the invasion-negative stratum
    idx_m0 <- grp != pos_lab
    ci_pair <- cuminc(ftime = tta[idx_m0], fstatus = sta[idx_m0], group = grp[idx_m0], cencode = 0)
    entry$m0_cif <- list(
      n_total = nrow(xa),
      gray_test_3grp_p = unname(signif(ci_m0$Tests[1, 2], 6)),
      gray_test_m0_pair_p = unname(signif(ci_pair$Tests[1, 2], 6)),
      curves = curves
    )
  }
  out[[coh]] <- entry
}

writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA), file.path(res_dir, "fine_gray_results.json"))
oof_df <- do.call(rbind, oof_rows)
write.csv(oof_df, file.path(res_dir, "fine_gray_oof_cif.csv"), row.names = FALSE)
sink(file.path(dirname(res_dir), "06_verification", "r_session_info.txt")); print(sessionInfo()); sink()
cat("Fine-Gray + Aalen-Johansen M0 CIF done\n")
