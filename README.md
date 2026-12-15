# Routine Tumor DNA Sequencing Does Not Improve Early Recurrence Prediction After Hepatocellular Carcinoma Resection: An International Multi-Cohort Validation

Analysis scripts, figure-generation code, and aggregate summary outputs supporting the study above. All inputs derive exclusively from publicly available, de-identified datasets.

## Contents

### `code/`
- `code/01_download_full_genomics.py`
- `code/02_harmonize_cohorts.py`
- `code/03_analysis_master.py`
- `code/03b_fine_gray.R`
- `code/04_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/analysis_dataset.csv`
- `results/cohort_flow.json`
- `results/download_log.txt`
- `results/fine_gray_oof_cif.csv`
- `results/fine_gray_results.json`
- `results/master_results.json`
- `results/trackA_iecv_oof_predictions.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
