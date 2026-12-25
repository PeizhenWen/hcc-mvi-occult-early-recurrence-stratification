# Routine tumor DNA sequencing does not improve early hepatocellular carcinoma recurrence prediction

Reproducible Python (3.10) and R (4.5.3) cross-continental clinical-genomic competing-risk modeling pipeline evaluating whether routine tumor DNA sequencing improves early recurrence prediction after hepatocellular carcinoma resection. Includes strict censoring-integrity harmonization (quarantining all 217 undated disease-free CLCA cases from primary binary endpoints), primary bidirectional cross-cohort Fine-Gray competing-risk modeling (`03c_competing_risk_master.R` with full IEEE-754 precision `digits = NA`), independent Python dual-engine verification, vector figure generation, and frozen aggregate outputs.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/01_download_full_genomics.py`
- `code/02_harmonize_cohorts.py`
- `code/03_analysis_master.py`
- `code/03b_fine_gray.R`
- `code/03c_competing_risk_master.R`
- `code/03d_dual_engine_verify.py`
- `code/04_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/analysis_dataset.csv`
- `results/bidirectional_oof.csv`
- `results/cohort_flow.json`
- `results/dual_engine_verification.json`
- `results/fine_gray_oof_cif.csv`
- `results/fine_gray_results.json`
- `results/master_results.json`
- `results/r_competing_risk_master.json`
- `results/stats_ledger.json`
- `results/trackA_iecv_oof_predictions.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Public Data Access

All primary cohorts are publicly accessible through cBioPortal (TCGA-LIHC, AMC-Korea, INSERM-France, MERiC-Basel, MSK-HCC, CLCA), NODE/CELL supplementary clinical-genomic tables (CHCC-HBV), and published open-access supplementary datasets as documented in `code/01_download_full_genomics.py` and `code/02_harmonize_cohorts.py`.

## Reproduction

1. Install Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify SHA-256 integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
3. Execute the analytical, independent R 4.5.3 cross-verification, and figure-generation scripts in order:

```bash
python code/01_download_full_genomics.py
python code/02_harmonize_cohorts.py
python code/03_analysis_master.py
Rscript code/03b_fine_gray.R
Rscript code/03c_competing_risk_master.R
python code/03d_dual_engine_verify.py
python code/04_generate_figures.py
```

## License

Released under the MIT License (see `LICENSE`).
