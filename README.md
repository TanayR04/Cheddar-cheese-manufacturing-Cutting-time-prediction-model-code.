Cheddar Cheese Manufacturing - Cutting Time Prediction Model

Tanay Raote (25220655)
MSc Biosystems Engineering, University College Dublin
Module: BSEN40090
Supervisors: Prof. Colm O'Donnell, Dr. Zhenjiao Du

What this is

This is the modelling code for my master's thesis on predicting cutting time in industrial Cheddar cheese manufacture. The script runs leave-one-out cross-validation across four regression models and two feature configurations, reproducing the results in Table 4 of the thesis, and generates Figures 6 and 7.

The three prediction targets are gel onset time (t_onset, minutes), storage modulus G' at 30 minutes (Gp_30min, Pa), and maximum G' over the full cure curve (Gp_max, Pa).

The four models compared are multiple linear regression, ridge regression, random forest, and XGBoost.

Two feature sets are used. Config A uses only the six FluorLite NIR/fluorescence time-parameters (P1 to P6). Config B adds milk temperature, protein content, and rennet concentration on top of those.

Requirements

MATLAB R2023a or later. The Statistics and Machine Learning Toolbox is optional. If it is present, random forest runs via MATLAB TreeBagger. If not, the script falls back to scikit-learn through the Python bridge automatically. Everything else uses only base MATLAB.

You also need Python 3.9 or later linked to MATLAB via pyenv, with the following packages installed:

pip install xgboost scikit-learn numpy

Before running, check the bridge is working:

pyenv
py.list({1, 2, 3})

If py.list throws an error, fix the Python environment before running the script. The script will catch it and tell you, but nothing will run without a working bridge.

The script expects MilkcoagulationtrialsData_JL.mat in the same folder. This file contains data from 81 industrial Cheddar manufacture trials collected at a commercial facility in Ireland. It is not included in this repository because it contains proprietary industry data. Contact the thesis supervisors regarding access.

How to run

Place main_thesis_code.m and MilkcoagulationtrialsData_JL.mat in the same folder, open MATLAB, navigate to that folder, and run:

main_thesis_code

The script prints progress to the command window as it goes. LOOCV takes several minutes because each XGBoost fold calls Python. That is expected.

Outputs

All outputs go into a folder called reproduction_outputs which the script creates automatically.

Table4_Reproduction.csv contains the LOOCV R2 and RMSE for all model, target, and config combinations.

Figure6_FeatureImportance.png shows Ridge absolute coefficients and RF permutation importance for each target.

Figure7_Correlation.png is the Pearson correlation heatmap across all features and targets.

Data notes

8 of the 81 rheometer records load as complex-valued matrices due to a MATLAB HDF5 quirk. These are dropped automatically, leaving n=73 for all modelling, which matches the sample count in the thesis.

The six FluorLite time-parameters (P1 to P6) are loaded directly from the data file as supplied. They were extracted from the raw NIR backscatter and fluorescence time-series by the original processing pipeline at the dairy facility.

The data file contains a Rennettype variable but it is a 1x6 lookup table, not a per-sample vector. It cannot be matched to individual trials without information that is not in the file, so it is excluded from all models.

One sample has a sensor spike at the very start of its G' cure curve that briefly crosses 1 Pa before dropping back. Its gel onset time reflects that spike rather than a real gel onset. It is kept in to stay consistent with the thesis. To exclude it, set t_onset(50) = NaN before the LOOCV section and re-run.

Feature importance

For ridge regression, importance is the absolute value of the standardised coefficient. For random forest, importance is OOB permutation importance when MATLAB TreeBagger is available, or scikit-learn permutation_importance when it is not. The plot titles and command window output show which method ran.

Contact

Tanay Raote
25220655@ucdconnect.ie
UCD School of Biosystems and Food Engineering
