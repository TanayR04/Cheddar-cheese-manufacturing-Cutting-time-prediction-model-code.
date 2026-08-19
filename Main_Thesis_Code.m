%% Main_Thesis_Reproduction.m
% Tanay Raote (25220655) | BSEN40090 | UCD
% Supervisors: Prof. Colm O'Donnell, Dr. Zhenjiao Du
% Please refer to the readme file for instructions on how to run the code
% Runs LOOCV for all four models (MLR, Ridge, RF, XGBoost) across three
% targets and two feature configs, then saves Table 4, Figure 6, and
% Figure 7 to the output folder.

clear; clc; close all;

%% Configuration
DATA_FILE    = 'MilkcoagulationtrialsData_JL.mat';
OUTPUT_DIR   = 'reproduction_outputs';
GP_THRESH    = 1.0;     % Pa, gel onset threshold
TARGET_TIME  = 30.0;    % min, interpolation point for Gp_30min
RIDGE_LAMBDA = 1.0;

% XGBoost settings
XGB_N_ESTIMATORS  = 300;
XGB_LEARNING_RATE = 0.05;
XGB_MAX_DEPTH     = 2;
XGB_SUBSAMPLE     = 0.8;
XGB_COLSAMPLE     = 1.0;
XGB_SEED          = 42;

RNG_SEED = 42;
rng(RNG_SEED);

if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end

%% Check Python bridge
fprintf('Checking Python bridge...\n');
try
    pe = pyenv;
    fprintf('  Python: %s (status: %s)\n', pe.Version, string(pe.Status));
    test = py.list({1, 2, 3});
    fprintf('  py.list test OK: %s\n', string(test));
catch ME
    error('Python bridge not working. Check pyenv and py.list({1,2,3}) manually.\n%s', ME.message);
end

try
    py.importlib.import_module('xgboost');
    fprintf('  xgboost module import OK.\n');
catch ME
    error('xgboost not found in this Python environment. Run: pip install xgboost\n%s', ME.message);
end

% Check RF backend once up front rather than inside every LOOCV fold
global USING_RF_BACKEND
USING_RF_BACKEND = '';
try
    hasToolbox = license('test', 'Statistics_Toolbox') && ~isempty(ver('stats'));
catch
    hasToolbox = false;
end
if hasToolbox
    try
        testRF = TreeBagger(5, [1 2; 3 4; 5 6], [1; 2; 3], 'Method', 'regression'); %#ok<NASGU>
        USING_RF_BACKEND = 'matlab_treebagger';
        fprintf('  Random Forest backend: MATLAB TreeBagger.\n');
    catch
        hasToolbox = false;
    end
end
if ~hasToolbox
    try
        py.importlib.import_module('sklearn');
        USING_RF_BACKEND = 'python_sklearn';
        fprintf('  Statistics and Machine Learning Toolbox not available. Random Forest backend: Python sklearn.RandomForestRegressor (via pyenv).\n');
    catch ME
        error('No RF backend found. Install scikit-learn (pip install scikit-learn) or the MATLAB Statistics Toolbox.\n%s', ME.message);
    end
end

%% Load data
fprintf('\nLoading data from %s ...\n', DATA_FILE);
if ~isfile(DATA_FILE)
    error('Data file not found: %s', DATA_FILE);
end

m = load(DATA_FILE);
nSamples = 81;

% Make sure Parameters is [81 x 6], transpose if the file stored it the other way
Parameters = double(m.Parameters);
if size(Parameters, 1) == 6 && size(Parameters, 2) == nSamples
    Parameters = Parameters';
elseif ~(size(Parameters, 1) == nSamples && size(Parameters, 2) == 6)
    error('Parameters has unexpected shape [%d x %d].', size(Parameters,1), size(Parameters,2));
end

Temperature = double(m.Temperature(:));
Protein     = double(m.Protein(:));
RennetConc  = double(m.Rennetconcentration(:));
% Rennettype is a 1x6 lookup table, not one value per sample, so it is left out

R1a = m.R1a;   % [81 x 2] cell: column 1 is filename, column 2 is rheometer matrix
if size(R1a, 1) ~= nSamples || size(R1a, 2) ~= 2
    error('R1a has unexpected shape [%d x %d].', size(R1a,1), size(R1a,2));
end

%% Extract targets from rheometer curves
% Each rheometer matrix is [5 x N] where row 1 is time in minutes and row 3 is G' in Pa.
% 8 samples load as complex-valued due to a MATLAB HDF5 quirk and are dropped, leaving 73.
fprintf('\nDeriving targets from rheometer curves...\n');

valid    = true(nSamples, 1);
t_onset  = NaN(nSamples, 1);
Gp_30min = NaN(nSamples, 1);
Gp_max   = NaN(nSamples, 1);

for i = 1:nSamples
    data = R1a{i, 2};
    if ~isreal(data) || isempty(data) || ~isnumeric(data)
        valid(i) = false;
        continue
    end

    % Handle both [5 x N] and [N x 5] orientations in case the file stored it transposed
    if size(data, 1) == 5 && size(data, 2) ~= 5
        % already the right shape
    elseif size(data, 2) == 5 && size(data, 1) ~= 5
        data = data';
    elseif size(data, 1) == 5 && size(data, 2) == 5
        warning('Sample %d: ambiguous 5x5 shape, skipping.', i);
        valid(i) = false;
        continue
    else
        warning('Sample %d: unexpected shape [%d x %d], skipping.', i, size(data,1), size(data,2));
        valid(i) = false;
        continue
    end

    t  = data(1, :);
    gp = data(3, :);

    % Gel onset time: first point where G' reaches 1 Pa
    idx_onset = find(gp >= GP_THRESH, 1, 'first');
    if ~isempty(idx_onset)
        t_onset(i) = t(idx_onset);
    end

    % G' at 30 min, only computed if the curve actually runs that long
    if t(1) <= TARGET_TIME - 3 && t(end) >= TARGET_TIME - 3
        Gp_30min(i) = interp1(t, gp, TARGET_TIME, 'linear', NaN);
    end

    % Peak G' over the full cure curve
    Gp_max(i) = max(gp);
end

fprintf('  Valid (real-valued) samples: %d of %d\n', sum(valid), nSamples);
fprintf('  t_onset:  n=%d  mean=%.2f  std=%.2f\n', sum(~isnan(t_onset) & valid), ...
    nanmean_local(t_onset(valid)), nanstd_local(t_onset(valid)));
fprintf('  Gp_30min: n=%d  mean=%.2f  std=%.2f\n', sum(~isnan(Gp_30min) & valid), ...
    nanmean_local(Gp_30min(valid)), nanstd_local(Gp_30min(valid)));
fprintf('  Gp_max:   n=%d  mean=%.2f  std=%.2f\n', sum(~isnan(Gp_max) & valid), ...
    nanmean_local(Gp_max(valid)), nanstd_local(Gp_max(valid)));

% One sample has a sensor spike at the very start of its G' curve that briefly
% crosses 1 Pa before dropping back. Its t_onset reflects that spike, not a real
% gel onset. It is kept in to stay consistent with the thesis. To remove it: t_onset(50) = NaN;

%% Feature configurations
P        = Parameters;
Config_A = P;                                       % FluorLite parameters only (P1 to P6)
Config_B = [P, Temperature, Protein, RennetConc];  % FluorLite plus process conditions

targets = struct('name', {'t_onset', 'Gp_30min', 'Gp_max'}, ...
                  'values', {t_onset, Gp_30min, Gp_max});
configs = struct('name', {'A_FluorLiteOnly', 'B_FluorLite_Process'}, ...
                  'X', {Config_A, Config_B});

%% LOOCV
fprintf('\nRunning LOOCV (XGBoost folds call Python, so this takes a few minutes)...\n');

resultRows = {};
rowIdx = 1;

for tIdx = 1:numel(targets)
    y_all = targets(tIdx).values;
    tname = targets(tIdx).name;

    for cIdx = 1:numel(configs)
        X_all = configs(cIdx).X;
        cname = configs(cIdx).name;

        mask   = valid & ~isnan(y_all);
        idx    = find(mask);
        n      = numel(idx);
        y_true = y_all(idx);

        pred_mlr   = NaN(n, 1);
        pred_ridge = NaN(n, 1);
        pred_rf    = NaN(n, 1);
        pred_xgb   = NaN(n, 1);

        for k = 1:n
            testSample   = idx(k);
            trainSamples = idx([1:k-1, k+1:n]);

            X_tr = X_all(trainSamples, :);
            y_tr = y_all(trainSamples);
            X_te = X_all(testSample, :);

            % Standardise using training fold statistics only, no leakage from test
            mu = mean(X_tr, 1);
            sd = std(X_tr, 0, 1);
            sd(sd == 0) = 1;
            X_tr_sc = (X_tr - mu) ./ sd;
            X_te_sc = (X_te - mu) ./ sd;

            % MLR
            X_tr_aug    = [ones(size(X_tr_sc,1),1), X_tr_sc];
            b           = X_tr_aug \ y_tr;
            pred_mlr(k) = [1, X_te_sc] * b;

            % Ridge
            [ybar, slopes] = ridgeRegress(X_tr_sc, y_tr, RIDGE_LAMBDA);
            pred_ridge(k)  = ybar + X_te_sc * slopes;

            % Random Forest
            pred_rf(k) = rfPredictOneFold(X_tr_sc, y_tr, X_te_sc);

            % XGBoost
            pred_xgb(k) = xgbPredictOneFold(X_tr_sc, y_tr, X_te_sc, ...
                XGB_N_ESTIMATORS, XGB_LEARNING_RATE, XGB_MAX_DEPTH, ...
                XGB_SUBSAMPLE, XGB_COLSAMPLE, XGB_SEED);
        end

        [r2_mlr,   rmse_mlr]   = r2rmse(y_true, pred_mlr);
        [r2_ridge, rmse_ridge] = r2rmse(y_true, pred_ridge);
        [r2_rf,    rmse_rf]    = r2rmse(y_true, pred_rf);
        [r2_xgb,   rmse_xgb]   = r2rmse(y_true, pred_xgb);

        resultRows(rowIdx, :) = {tname, cname, n, ...
            r2_mlr, rmse_mlr, r2_ridge, rmse_ridge, r2_rf, rmse_rf, r2_xgb, rmse_xgb};
        rowIdx = rowIdx + 1;

        fprintf('  %-10s %-22s n=%d  MLR R2=%.3f RMSE=%.3f | Ridge R2=%.3f RMSE=%.3f | RF R2=%.3f RMSE=%.3f | XGB R2=%.3f RMSE=%.3f\n', ...
            tname, cname, n, r2_mlr, rmse_mlr, r2_ridge, rmse_ridge, r2_rf, rmse_rf, r2_xgb, rmse_xgb);
    end
end

resultsTable = cell2table(resultRows, 'VariableNames', ...
    {'Target', 'Config', 'n', 'MLR_R2', 'MLR_RMSE', 'Ridge_R2', 'Ridge_RMSE', ...
     'RF_R2', 'RF_RMSE', 'XGB_R2', 'XGB_RMSE'});

writetable(resultsTable, fullfile(OUTPUT_DIR, 'Table4_Reproduction.csv'));
fprintf('\nSaved: %s\n', fullfile(OUTPUT_DIR, 'Table4_Reproduction.csv'));
disp(resultsTable);

%% Figure 6: Feature importance
fprintf('\nBuilding Figure 6 (feature importance)...\n');

figure('Position', [50 50 1200 800]);
plotIdx = 1;

for tIdx = 1:numel(targets)
    y_all = targets(tIdx).values;
    tname = targets(tIdx).name;
    mask  = valid & ~isnan(y_all);
    idx   = find(mask);

    X_all = Config_B;
    y_use = y_all(idx);
    X_use = X_all(idx, :);
    mu = mean(X_use, 1); sd = std(X_use, 0, 1); sd(sd==0) = 1;
    X_sc = (X_use - mu) ./ sd;

    % Ridge importance: absolute value of standardised coefficients
    [~, slopes]    = ridgeRegress(X_sc, y_use, RIDGE_LAMBDA);
    coefImportance = abs(slopes);

    % RF importance: OOB permutation if TreeBagger is available, sklearn permutation otherwise
    if strcmp(USING_RF_BACKEND, 'matlab_treebagger')
        rfModel      = TreeBagger(300, X_sc, y_use, 'Method', 'regression', ...
                                  'MinLeafSize', 1, 'OOBPredictorImportance', 'on');
        rfImportance = rfModel.OOBPermutedPredictorDeltaError;
    else
        sklearn_ensemble = py.importlib.import_module('sklearn.ensemble');
        sklearn_inspect  = py.importlib.import_module('sklearn.inspection');
        X_py    = py.numpy.array(X_sc);
        y_py    = py.numpy.array(y_use(:)');
        rfModel = sklearn_ensemble.RandomForestRegressor(pyargs( ...
            'n_estimators', int32(300), 'min_samples_leaf', int32(1), ...
            'random_state', int32(42)));
        rfModel.fit(X_py, y_py);
        permResult   = sklearn_inspect.permutation_importance(rfModel, X_py, y_py, ...
            pyargs('n_repeats', int32(20), 'random_state', int32(42)));
        rfImportance = double(permResult{'importances_mean'});
        fprintf('  (Figure 6, %s: RF importance via sklearn permutation_importance, TreeBagger unavailable)\n', tname);
    end

    featNames = {'P1','P2','P3','P4','P5','P6','Temperature','Protein','RennetConc'};

    subplot(2, 3, plotIdx);
    bar(coefImportance);
    set(gca, 'XTickLabel', featNames, 'XTickLabelRotation', 45);
    title(sprintf('%s - Ridge |coef|', tname), 'Interpreter', 'none');
    plotIdx = plotIdx + 1;

    subplot(2, 3, plotIdx);
    bar(rfImportance);
    set(gca, 'XTickLabel', featNames, 'XTickLabelRotation', 45);
    title(sprintf('%s - RF permutation importance', tname), 'Interpreter', 'none');
    plotIdx = plotIdx + 1;
end

sgtitle('Figure 6: Feature importance (Ridge coefficients and RF permutation)');
saveas(gcf, fullfile(OUTPUT_DIR, 'Figure6_FeatureImportance.png'));
fprintf('  Saved: %s\n', fullfile(OUTPUT_DIR, 'Figure6_FeatureImportance.png'));

%% Figure 7: Pearson correlation heatmap
fprintf('\nBuilding Figure 7 (correlation panel)...\n');

featNames = {'P1','P2','P3','P4','P5','P6','Temperature','Protein','RennetConc'};
featVals  = [P, Temperature, Protein, RennetConc];
targNames = {'t_onset','Gp_30min','Gp_max'};
targVals  = [t_onset, Gp_30min, Gp_max];

corrMat = NaN(numel(featNames), numel(targNames));
for f = 1:numel(featNames)
    for t = 1:numel(targNames)
        mask = valid & ~isnan(targVals(:,t)) & ~isnan(featVals(:,f));
        tmp  = corrcoef(featVals(mask, f), targVals(mask, t));
        corrMat(f, t) = tmp(1, 2);
    end
end

figure('Position', [50 50 900 600]);
imagesc(corrMat, [-1, 1]);
colormap(redblue_local());
colorbar;
set(gca, 'XTick', 1:numel(targNames), 'XTickLabel', targNames, ...
         'YTick', 1:numel(featNames), 'YTickLabel', featNames);
title('Figure 7: Pearson correlation, features vs targets');
for f = 1:numel(featNames)
    for t = 1:numel(targNames)
        text(t, f, sprintf('%+.2f', corrMat(f,t)), 'HorizontalAlignment', 'center');
    end
end
saveas(gcf, fullfile(OUTPUT_DIR, 'Figure7_Correlation.png'));
fprintf('  Saved: %s\n', fullfile(OUTPUT_DIR, 'Figure7_Correlation.png'));

fprintf('\nDone. All outputs written to: %s\n', OUTPUT_DIR);

%% Local functions

function [ybar, slopes] = ridgeRegress(X, y, lambda)
    % Closed-form ridge regression on pre-standardised X.
    % Intercept is fitted as the mean of y with no regularisation penalty.
    ybar   = mean(y);
    yc     = y - ybar;
    p      = size(X, 2);
    A      = X' * X + lambda * eye(p);
    slopes = A \ (X' * yc);
end

function [r2, rmse] = r2rmse(y_true, y_pred)
    ss_res = sum((y_true - y_pred).^2);
    ss_tot = sum((y_true - mean(y_true)).^2);
    r2     = 1 - ss_res / ss_tot;
    rmse   = sqrt(mean((y_true - y_pred).^2));
end

function pred = rfPredictOneFold(X_tr, y_tr, X_te)
    global USING_RF_BACKEND
    if strcmp(USING_RF_BACKEND, 'matlab_treebagger')
        rfModel = TreeBagger(300, X_tr, y_tr, 'Method', 'regression', 'MinLeafSize', 1);
        pred    = predict(rfModel, X_te);
    else
        sklearn_ensemble = py.importlib.import_module('sklearn.ensemble');
        X_tr_py = py.numpy.array(X_tr);
        y_tr_py = py.numpy.array(y_tr(:)');
        X_te_py = py.numpy.array(X_te).reshape(int32(1), int32(-1));
        model   = sklearn_ensemble.RandomForestRegressor(pyargs( ...
            'n_estimators',     int32(300), ...
            'min_samples_leaf', int32(1), ...
            'random_state',     int32(42)));
        model.fit(X_tr_py, y_tr_py);
        predPy  = model.predict(X_te_py);
        predArr = double(predPy);
        pred    = predArr(1);
    end
end

function pred = xgbPredictOneFold(X_tr, y_tr, X_te, nEst, lr, maxDepth, subsample, colsample, seed)
    xgb = py.importlib.import_module('xgboost');

    X_tr_py = py.numpy.array(X_tr);
    y_tr_py = py.numpy.array(y_tr(:)');
    X_te_py = py.numpy.array(X_te).reshape(int32(1), int32(-1));

    model = xgb.XGBRegressor(pyargs( ...
        'n_estimators',     int32(nEst), ...
        'learning_rate',    lr, ...
        'max_depth',        int32(maxDepth), ...
        'subsample',        subsample, ...
        'colsample_bytree', colsample, ...
        'random_state',     int32(seed), ...
        'verbosity',        int32(0)));

    model.fit(X_tr_py, y_tr_py);
    predPy  = model.predict(X_te_py);
    predArr = double(predPy);
    pred    = predArr(1);
end

function m = nanmean_local(v)
    m = mean(v(~isnan(v)));
end

function s = nanstd_local(v)
    s = std(v(~isnan(v)));
end

function cmap = redblue_local()
    n    = 128;
    top  = [linspace(1,1,n)', linspace(1,0,n)', linspace(1,0,n)'];
    bot  = [linspace(0,1,n)', linspace(0,1,n)', linspace(1,1,n)'];
    cmap = [bot; top];
end
