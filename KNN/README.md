# PM2.5 daily forecasting with KNN

## Installation
    pip install -r requirements.txt

## Data
Place in `data/`: shared_cleaned_dataset.csv, folds_temporal.json, folds_spatial.json, folds_standard.json

## Run (from this folder, in this order)
    python src/01_check.py          # data and fold checks
    python src/02_baseline.py       # mean baseline and default KNN
    python src/03_train_cv.py       # tuning and temporal / spatial / random CV
    python src/04_analyse.py        # training-set size and permutation importance
    python src/05_test_final.py     # final test 2025-2026
    python src/06_complements.py    # robustness, statistics, stability, local cases

## Protocol
- Inputs: temperature, pressure, wind u/v, NO2, CO, O3, AOD, day-of-year sine/cosine.
- Imputation (median + missingness indicator) and scaling are fitted on training data only.
- Grid search: 24 configurations, seed 42, inner splits inside each training fold.
- Primary metric: RMSE. MAPE is omitted because some observed values are close to zero.
- Results are written to `results/`.
