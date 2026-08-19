# Cheddar Cheese Manufacturing - Cutting Time Prediction Model

**Tanay Raote (25220655)**  
MSc Biosystems Engineering, University College Dublin  
Module: BSEN40090  
Supervisors: Prof. Colm O'Donnell, Dr. Zhenjiao Du

---

## What this is

This repository contains the modelling code for my master's thesis on predicting cutting time in industrial Cheddar cheese manufacture. The script runs leave-one-out cross-validation (LOOCV) across four regression models and two feature configurations, reproducing the results in Table 4 of the thesis, and generates Figures 6 and 7.

The three prediction targets are:

- Gel onset time (t_onset, minutes)
- Storage modulus G' at 30 minutes (Gp_30min, Pa)
- Maximum G' over the full cure curve (Gp_max, Pa)

The four models compared are multiple linear regression (MLR), ridge regression, random forest (RF), and XGBoost.

Two feature sets are used throughout. Config A uses only the six FluorLite NIR/fluorescence time-parameters (P1 to P6). Config B adds milk temperature, protein content, and rennet concentration on top of those.

---

## Requirements

**MATLAB**

Any release from R2023a onwards should work. The Statistics and Machine Learning Toolbox is optional. If it is present, random forest runs via MATLAB's TreeBagger. If not, the script falls back automatically to scikit-learn through the Python bridge. Everything else in the script uses only base MATLAB.

**Python**

You need a Python 3.9 or later environment linked to MATLAB via `pyenv`. The following packages must be installed in that environment:

```
pip install xgboost scikit-learn numpy
```

Before running the script, confirm the bridge is live:

```matlab
pyenv
py.list({1, 2, 3})
```

If `py.list` throws an error, fix the Python environment first. The script will catch the failure and tell you, but nothing will run without a working bridge.

**Data file**

The script expects `MilkcoagulationtrialsData_JL.mat` in the same directory as the script. This is a MATLAB v7.3 (HDF5) file containing data from 81 industrial Cheddar manufacture trials collected at a commercial facility in Ireland.

The file is not included in this repository because it contains proprietary industry data. Contact the thesis supervisors regarding access.

---

## How to run

1. Place `Main_Thesis_Reproduction.m` and `MilkcoagulationtrialsData_JL.mat` in the same folder.
2. Open MATLAB and navigate to that folder.
3. Run:

```matlab
Main_Thesis_Reproduction
```

The script will print progress to the command window as it goes. LOOCV takes several minutes because each XGBoost fold calls Python. That is expected.

---

## Outputs

All outputs are written to a folder called `reproduction_outputs` which the script creates automatically.

| File | Description |
|------|-------------|
| `Table4_Reproduction.csv` | LOOCV R2 and RMSE for all model/target/config combinations |
| `Figure6_FeatureImportance.png` | Ridge absolute coefficients and RF permutation importance per target |
| `Figure7_Correlation.png` | Pearson correlation heatmap, all features against all targets |

---

## Data notes

**Valid samples:** 8 of the 81 rheometer records contain complex-valued matrices, which is a MATLAB HDF5 loading artefact rather than a real measurement issue. These 8 samples are excluded automatically, leaving n=73 for all modelling, which matches the sample count reported throughout the thesis.

**FluorLite parameters:** The six time-parameters (P1 to P6) are loaded directly from the data file as supplied. They were extracted from the raw NIR backscatter and fluorescence time-series by the original data processing pipeline at the dairy facility. That extraction script was not available during this work, so this code uses the pre-computed values as inputs rather than re-deriving them.

**Rennet type:** The data file contains a `Rennettype` variable, but it is a 1x6 lookup table, not a per-sample vector. It cannot be aligned to individual trials without additional information that is not in the file, so it is excluded from all models.

**Sample with G' artefact:** One sample shows a sensor transient at the very start of its G' cure curve, where the signal briefly exceeds 1 Pa before dropping back. Its gel onset time therefore reflects this artefact rather than a true gel onset. It is kept in the analysis as-is to remain consistent with the thesis. To exclude it, set `t_onset(50) = NaN` before the LOOCV section and re-run.

---

## Feature importance method

The feature importance plots in Figure 6 use two approaches.

For ridge regression, importance is the absolute value of the standardised regression coefficient. For random forest, importance is out-of-bag permutation importance when MATLAB's TreeBagger is available, or scikit-learn's `permutation_importance` on the full training set when it is not. The plot titles and command window output identify which method was used for a given run.

No SHAP analysis was implemented in this work.

---

## XGBoost hyperparameters

The XGBoost settings in the configuration block at the top of the script were found to produce results that closely match the thesis Table 4 values. The maximum deviation across all six target/config rows is 0.011 in R2 and 0.040 in RMSE. These are not guaranteed to be identical to the original pipeline settings, as the original hyperparameter search log was not available during this work.

| Parameter | Value |
|-----------|-------|
| n_estimators | 300 |
| learning_rate | 0.05 |
| max_depth | 2 |
| subsample | 0.8 |
| colsample_bytree | 1.0 |
| random_state | 42 |

---

## Repository structure

```
.
+-- Main_Thesis_Reproduction.m    % main script
+-- README.md                     % this file
+-- reproduction_outputs/         % created on first run
    +-- Table4_Reproduction.csv
    +-- Figure6_FeatureImportance.png
    +-- Figure7_Correlation.png
```

---

## Contact

Tanay Raote  
25220655@ucdconnect.ie  
UCD School of Biosystems and Food Engineering
