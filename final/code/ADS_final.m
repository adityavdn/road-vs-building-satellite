function ADS_final(mode, varargin)
%ADS_FINAL  Final pipeline for CMP-L014-0 Applications of Data Science.
%
% Continues ADS_midterm.m on the same Kaggle data, sample and folds. The mid-term
% ended with this plan for the final stage:
%   (1) drop redundant attributes (Fisher's score) and tune the linear SVM;
%   (2) slide the chosen model over whole images to draw road maps;
%   risks: vary the patch size (32-96 px) and the purity (0.5-0.8).
% This file does those three things, adds hyper-parameter tuning for the RBF SVM,
% repeats the statistics on the final sample, and explains the models with the
% Week 1 XAI methods used in the mid-term (permutation importance, white-box weights,
% counterfactuals), plus partial dependence for the black-box RBF SVM.
% Modes (all reuse the hand-coded helpers in this one file):
%   ADS_final            full pipeline (results_final/)
%   ADS_final('xai')     only the XAI stage, from results_final/final.mat
%   ADS_final('extra')   third class, image bootstrap and seeds, exact SVM (SMO),
%                        SHAP explanation map, damage flag (results_final/extra/)
%   ADS_final('lab')     twelve more experiments on the finished models (results_final/lab/):
%                        conformal sets, calibration, surrogate tree, ablation, learning
%                        curve, leakage test, t-SNE, robustness and its repair, graph cut, scan animation
%   ADS_final('selftest') every hand-coded routine against MATLAB's built-in
%   ADS_final('demo')    click a 64 px patch, see its class, reasons and what flips it
%   ADS_final('demo', [row col])  the same for one point, printed (no figure)
%
% INPUT : DATA_DIR with images/imageNNNN.jpg and masks/maskNNNN.png
%         (Kaggle "Multi-Source Satellite Imagery for Segmentation", CC0).
%         If it is missing, the public zip is downloaded from Kaggle (Task 7).
% OUTPUT: RESULTS_DIR (results_final/) with tables (*.csv) and figures (*.png).
%
% BUILT-IN POLICY: as in the mid-term. Every method, and the basic maths, is written
% by hand in the helper sections at the end of this file. Only the language, array
% tools, file reading/writing and plotting are MATLAB's.
% Runs in MATLAB R2016b or later. parfor runs serially when no pool is open.

%% ---------------------------------------------------------------- settings
codeDir = fileparts(mfilename('fullpath'));
if exist(fullfile(codeDir, '..', 'all'), 'dir')
    baseDir = fullfile(codeDir, '..');
else
    baseDir = codeDir;
end
DATA_DIR    = fullfile(baseDir, 'all');
DATA_URL    = ['https://www.kaggle.com/api/v1/datasets/download/hammadjavaid/' ...
               'multi-source-satellite-imagery-for-segmentation?datasetVersionNumber=1'];
RESULTS_DIR = fullfile(baseDir, 'results_final');
P0       = 64;              % mid-term patch size
PUR0     = 0.60;            % mid-term purity
N_PER    = 400;             % patches per class (brief asks for >= 200)
SEED     = 2026;            % same seed as the mid-term, so the main sample is identical
K_FOLD   = 5;
P_GRID   = [32 64 96];      % patch-size test (purity 0.60)
PUR_GRID = [0.5 0.6 0.7 0.8];   % purity test (patch 64)
K_GRID   = [5 10 15 20 25 34];  % features kept after Fisher ranking
LAM_GRID = [1e-4 1e-3 1e-2 1e-1];   % linear SVM penalty
RBF_LAM  = [0.25 1 4];      % RBF SVM: multiplier of lambda = 1/n
RBF_SIG  = [0.5 1 2];       % RBF SVM: multiplier of the median-distance width
N_MAP    = 2;               % whole images mapped per test fold
MAP_MAX  = 1536;            % maps use the top-left MAP_MAX x MAP_MAX crop of big images
COL6 = [60 16 152; 132 41 246; 110 193 228; 254 221 58; 226 169 41; 155 155 155];
BUILDING = 1;  ROAD = 3;
CLR_ROAD = COL6(ROAD, :) / 255;  CLR_BLD = COL6(BUILDING, :) / 255;
if nargin > 0 && strcmp(mode, 'xai')        % XAI only, from the saved final sample
    S = load(fullfile(RESULTS_DIR, 'final.mat'));
    xaiStage(S.FEAT, S.y, S.foldOf, S.chR, S.names, SEED, RESULTS_DIR, CLR_ROAD, CLR_BLD);
    return
end
if nargin > 0 && strcmp(mode, 'selftest'), selftest(RESULTS_DIR); return; end

zipFile = fullfile(baseDir, 'all.zip');
if ~exist(DATA_DIR, 'dir') && ~exist(zipFile, 'file')
    fprintf('Downloading the dataset (573 MB) from Kaggle ...\n');
    websave(zipFile, DATA_URL, weboptions('Timeout', 900));
end
if ~exist(DATA_DIR, 'dir'), unzip(zipFile, baseDir); end
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end
tic;
if nargin > 0 && strcmp(mode, 'extra')
    C = struct('dataDir', DATA_DIR, 'out', RESULTS_DIR, 'COL6', COL6, 'P', P0, 'pur', PUR0, ...
               'n', N_PER, 'seed', SEED, 'K', K_FOLD, 'GR', gridOf(RBF_LAM, RBF_SIG), ...
               'mapMax', MAP_MAX, 'ROAD', ROAD, 'BUILDING', BUILDING);
    extraStage(C);
    return
end
if nargin > 0 && strcmp(mode, 'lab')
    C = struct('dataDir', DATA_DIR, 'out', RESULTS_DIR, 'COL6', COL6, 'P', P0, 'pur', PUR0, ...
               'n', N_PER, 'seed', SEED, 'K', K_FOLD, 'GR', gridOf(RBF_LAM, RBF_SIG), ...
               'mapMax', MAP_MAX, 'ROAD', ROAD, 'BUILDING', BUILDING);
    only = '';  if ~isempty(varargin), only = varargin{1}; end
    labStage(C, only);
    return
end
if nargin > 0 && strcmp(mode, 'demo')
    at = [];  if ~isempty(varargin), at = varargin{1}; end
    demoStage(DATA_DIR, RESULTS_DIR, at);
    return
end

%% ------------------------------------------- Task 2: label every mask once
nImg = 203;
Ls = cell(1, nImg);  valid = true(1, nImg);
for i = 1:nImg
    [L, ex] = labelMask(imread(fullfile(DATA_DIR, 'masks', sprintf('mask%04d.png', i))), COL6);
    Ls{i} = uint8(L);  valid(i) = ex >= 0.5;      % same corrupted-mask rule as the mid-term
end
fprintf('Masks labelled (%.0f s)\n', toc);

%% ------------------------ risk test: patch size and purity (mid-term plan)
% For each setting: rebuild the balanced sample, extract the 34 features, and score
% logistic regression and the RBF SVM with image-grouped 5-fold CV. The setting
% 64 px / 0.60 is the mid-term sample and becomes the main data set below.
cfg = [P_GRID' , PUR0 * ones(numel(P_GRID), 1); P0 * ones(numel(PUR_GRID), 1), PUR_GRID'];
cfg = cfg([1 2 3 4 6 7], :);                     % 64/0.60 appears once
PP  = zeros(size(cfg, 1), 9);   % P, purity, road avail, bld avail, n/class, accLR, accRBF, CI lo, CI hi
candP = cell(1, numel(P_GRID));               % one scan per patch size
for c = 1:size(cfg, 1)
    P = cfg(c, 1);  pur = cfg(c, 2);  ip = myFind(P_GRID == P);
    if isempty(candP{ip}), candP{ip} = candidates(Ls, valid, P, 0.5, ROAD, BUILDING); end
    candAll = candP{ip};
    cand = candAll(candAll(:, 5) >= pur, :);
    [sel, y, src, nAv] = sampleBalanced(cand, N_PER, SEED, ROAD, BUILDING, nImg);
    [FEAT, X] = patchFeatures(DATA_DIR, cand, sel, P);
    foldOf = imageFolds(src, K_FOLD, SEED + 2);
    s1 = zeros(numel(y), 1);  s2 = s1;
    for k = 1:K_FOLD
        tr = foldOf ~= k;  te = ~tr;
        s1(te) = predictLogReg(trainLogReg(FEAT(tr, :), y(tr), 0.05), FEAT(te, :)) - 0.5;
        [Ztr, Zte] = standardiseTrainTest(FEAT(tr, :), FEAT(te, :));
        s2(te) = rbfSvmScore(Ztr, y(tr), Zte);
    end
    nOk = mySum((s2 > 0) == (y == 1));
    [lo, hi] = wilsonCI(nOk, numel(y));
    PP(c, :) = [P, pur, nAv, numel(y) / 2, meanOf(double((s1 > 0) == (y == 1))), nOk / numel(y), lo, hi];
    fprintf('  P=%d purity=%.2f: %d/class, LR %.3f, RBF %.3f (%.0f s)\n', P, pur, numel(y) / 2, PP(c, 6:7), toc);
    if P == P0 && pur == PUR0                     % keep the main sample
        mFEAT = FEAT;  my = y;  msrc = src;  mfold = foldOf;  mX = X;  mCand = cand;  mSel = sel;
    end
end
writeTable(fullfile(RESULTS_DIR, 'patch_purity.csv'), ...
    'patch,purity,road_available,building_available,n_per_class,acc_LR,acc_RBF,rbf_ci_low,rbf_ci_high', PP);
FEAT = mFEAT;  y = my;  src = msrc;  foldOf = mfold;  X = mX;
[~, names] = extractFeatures(X(:, :, :, 1));
N = numel(y);  nF = numel(names);
datasetFigure(DATA_DIR, mCand, mSel, X, y, P0, CLR_ROAD, CLR_BLD, RESULTS_DIR);

%% ------------------------------------------ Task 4: statistics on the final sample
% Descriptive stats per class; Welch t and Mann-Whitney U per feature (Bonferroni
% 0.05/34); Cohen's d; Fisher score J = (mu_r - mu_b)^2 / (s_r^2 + s_b^2).
FS = fisherScore(FEAT, y);
ST = zeros(nF, 16);
for f = 1:nF
    a = FEAT(y == 1, f);  b = FEAT(y == 0, f);
    da = describe(a);  db = describe(b);
    [t, df, lpt, lo, hi] = welchT(a, b);
    [~, z, lpu, rb] = mannWhitney(a, b);
    ST(f, :) = [da([1 2 3]), db([1 2 3]), cohenD(a, b), t, df, lpt, lo, hi, z, lpu, rb, FS(f)];
end
fid = fopen(fullfile(RESULTS_DIR, 'stats_final.csv'), 'w');
fprintf(fid, ['feature,mean_road,median_road,sd_road,mean_bld,median_bld,sd_bld,cohen_d,welch_t,df,' ...
              'welch_log10p,diff_ci_low,diff_ci_high,mw_z,mw_log10p,rank_biserial,fisher\n']);
for f = 1:nF
    fprintf(fid, '%s,%s\n', names{f}, sprintf('%.5g,', ST(f, :)));
end
fclose(fid);
fOrd = descendingOrder(FS);
fprintf('Stats: %d/%d features significant (Welch, Bonferroni); top Fisher: %s, %s, %s\n', ...
        mySum(ST(:, 10) < myLog10(0.05 / nF)), nF, names{fOrd(1:3)});

%% ------------------------------------------ Task 6: tuned models (nested CV)
% Same image-grouped folds as the mid-term. Inside each outer training set an inner
% grouped CV picks (a) the number of Fisher-ranked, non-redundant features and the
% penalty of the linear SVM, and (b) the penalty and kernel width of the RBF SVM.
% The test fold never helps choose anything.
MODELS = {'Logistic regression', 'Linear SVM (mid-term)', 'Linear SVM + Fisher, tuned', ...
          'RBF SVM (mid-term)', 'RBF SVM tuned', 'Random forest'};
nM = numel(MODELS);  SC = zeros(N, nM);  TH = [0.5 0 0 0 0 0.5];
GL = gridOf(K_GRID, LAM_GRID);  GR = gridOf(RBF_LAM, RBF_SIG);
chL = zeros(K_FOLD, 2);  chR = zeros(K_FOLD, 2);  selCount = zeros(1, nF);
KC = zeros(K_FOLD, numel(K_GRID));                % descriptive curve: accuracy vs k
for k = 1:K_FOLD
    tr = foldOf ~= k;  te = ~tr;  ytr = y(tr);
    [Ztr, Zte] = standardiseTrainTest(FEAT(tr, :), FEAT(te, :));
    SC(te, 1) = predictLogReg(trainLogReg(FEAT(tr, :), ytr, 0.05), FEAT(te, :));
    SC(te, 2) = svmScore(Ztr, ytr, Zte);
    chL(k, :) = tuneGrid(@linSel, Ztr, ytr, foldOf(tr), GL);
    [SC(te, 3), keep] = linSel(Ztr, ytr, Zte, chL(k, :));
    selCount(keep) = selCount(keep) + 1;
    SC(te, 4) = rbfSvmScore(Ztr, ytr, Zte);
    chR(k, :) = tuneGrid(@rbfP, Ztr, ytr, foldOf(tr), GR);
    SC(te, 5) = rbfP(Ztr, ytr, Zte, chR(k, :));
    SC(te, 6) = forestScore(Ztr, ytr, Zte, 200, 6, SEED + 10 + k);
    for g = 1:numel(K_GRID)
        KC(k, g) = meanOf(double((linSel(Ztr, ytr, Zte, [K_GRID(g) 0.01]) > 0) == (y(te) == 1)));
    end
    fprintf('  fold %d: linear k=%d lambda=%g, RBF x%.2g lambda x%.2g sigma (%.0f s)\n', k, chL(k, :), chR(k, :), toc);
end
R = zeros(nM, 8);  MC = zeros(nM, 4);
ok = (SC >= TH) == (y == 1);
for m = 1:nM
    R(m, :) = binaryMetrics(SC(:, m), TH(m), y);
    b1 = mySum(ok(:, 1) & ~ok(:, m));  c1 = mySum(~ok(:, 1) & ok(:, m));
    b6 = mySum(ok(:, 6) & ~ok(:, m));  c6 = mySum(~ok(:, 6) & ok(:, m));
    MC(m, :) = [mcnemarExact(b1, c1), mcnemarExact(b6, c6), c1 - b1, c6 - b6];
end
[lo, hi] = deal(zeros(nM, 1));
for m = 1:nM, [lo(m), hi(m)] = aucCI(R(m, 8), mySum(y), N - mySum(y)); end
fid = fopen(fullfile(RESULTS_DIR, 'model_final.csv'), 'w');
fprintf(fid, ['model,accuracy,acc_ci_low,acc_ci_high,precision,recall,specificity,F1,AUC,auc_ci_low,auc_ci_high,' ...
              'mcnemar_vs_LR_log10p,mcnemar_vs_RF_log10p,net_wins_vs_LR,net_wins_vs_RF\n']);
for m = 1:nM
    fprintf(fid, '%s,%s\n', MODELS{m}, sprintf('%.4f,', [R(m, :), lo(m), hi(m), MC(m, :)]));
end
fclose(fid);
writeTable(fullfile(RESULTS_DIR, 'tuning.csv'), 'fold,k,lambda,rbf_lambda_mult,rbf_sigma_mult', [(1:K_FOLD)', chL, chR]);
fid = fopen(fullfile(RESULTS_DIR, 'fisher_selection.csv'), 'w');
fprintf(fid, 'feature,fisher,times_selected_of_5\n');
for f = fOrd(:)', fprintf(fid, '%s,%.4f,%d\n', names{f}, FS(f), selCount(f)); end
fclose(fid);
for m = 1:nM
    fprintf('  %-28s acc %.3f (%.3f-%.3f) F1 %.3f AUC %.3f  McNemar p: vs LR %s, vs RF %s\n', ...
            MODELS{m}, R(m, 1:3), R(m, 7), R(m, 8), pText(MC(m, 1)), pText(MC(m, 2)));
end

%% ------------------------------------------ road maps on held-out whole images
% Mid-term plan step 2. For each outer fold, the tuned RBF SVM is trained on that
% fold's training patches and slid (stride = P) over N_MAP images of the test fold.
% IoU of the road class is measured (a) over road + building pixels only, which is
% the problem the model was trained for, and (b) over all pixels, where land,
% vegetation and water must also be rejected.
MP = zeros(0, 7);   % image, windows, IoU road|road+bld, IoU all, precision all, recall all, frac other
mapShow = {};
for k = 1:K_FOLD
    tr = foldOf ~= k;
    [Ztr, ~, mu, sd] = standardiseKeep(FEAT(tr, :));
    imgsK = uniqueInts(src(foldOf == k));
    picked = 0;
    for i = reshape(imgsK, 1, [])
        Lr = Ls{i};
        if mySum(mySum(double(Lr == ROAD))) < 4 * P0 * P0, continue; end
        I = imread(fullfile(DATA_DIR, 'images', sprintf('image%04d.jpg', i)));
        H = myMin(size(I, 1), MAP_MAX);  W = myMin(size(I, 2), MAP_MAX);
        H = H - myMod(H, P0);  W = W - myMod(W, P0);
        I = I(1:H, 1:W, :);  Lr = Lr(1:H, 1:W);
        [rr, cc] = myMeshgrid(1:P0:H, 1:P0:W);  rr = rr(:);  cc = cc(:);  nw = numel(rr);
        Fw = zeros(nw, nF);
        parfor w = 1:nw
            Fw(w, :) = extractFeatures(I(rr(w):rr(w) + P0 - 1, cc(w):cc(w) + P0 - 1, :));
        end
        s = rbfP(Ztr, y(tr), (Fw - mu) ./ sd, chR(k, :));
        pred = false(H, W);
        for w = myFind(s > 0)'
            pred(rr(w):rr(w) + P0 - 1, cc(w):cc(w) + P0 - 1) = true;
        end
        road = Lr == ROAD;  rb = road | Lr == BUILDING;
        iouRB = mySum(mySum(double(pred & road & rb))) / myMax(mySum(mySum(double((pred | road) & rb))), 1);
        tp = mySum(mySum(double(pred & road)));
        MP(end + 1, :) = [i, nw, iouRB, tp / myMax(mySum(mySum(double(pred | road))), 1), ...
                          tp / myMax(mySum(mySum(double(pred))), 1), tp / myMax(mySum(mySum(double(road))), 1), ...
                          1 - mySum(mySum(double(rb))) / (H * W)]; %#ok<AGROW>
        if numel(mapShow) < 3, mapShow{end + 1} = {I, Lr, pred, MP(end, 3:4)}; end %#ok<AGROW>
        fprintf('  map image %d (%d windows): IoU road|road+bld %.3f, IoU all %.3f (%.0f s)\n', i, nw, MP(end, 3:4), toc);
        picked = picked + 1;
        if picked == N_MAP, break; end
    end
end
writeTable(fullfile(RESULTS_DIR, 'maps_iou.csv'), ...
    'image,windows,iou_road_within_road_building,iou_road_all_pixels,precision_all,recall_all,share_other_classes', MP);
fprintf('Maps: mean IoU road|road+bld %.3f, all pixels %.3f, precision %.3f, recall %.3f over %d images\n', ...
        meanOf(MP(:, 3)), meanOf(MP(:, 4)), meanOf(MP(:, 5)), meanOf(MP(:, 6)), size(MP, 1));

%% ------------------------------------------ Task 5: figures
try, set(groot, 'defaultFigureTheme', 'light'); catch, end   % white figures in dark-mode MATLAB Online
set(groot, 'defaultFigureColor', 'w');
top = fOrd(1:4);
Zall = zscore(FEAT);
fig = figure('Visible', 'off', 'Position', [0 0 900 700]);           % 3-D feature space
scatter3(FEAT(y == 1, top(1)), FEAT(y == 1, top(2)), FEAT(y == 1, top(3)), 14, CLR_ROAD, 'filled');  hold on
scatter3(FEAT(y == 0, top(1)), FEAT(y == 0, top(2)), FEAT(y == 0, top(3)), 14, CLR_BLD, 'filled');
xlabel(names{top(1)});  ylabel(names{top(2)});  zlabel(names{top(3)});  grid on;  view(40, 25);
legend({'road', 'building'});  title('Top three Fisher-ranked features');
saveFig(fig, RESULTS_DIR, 'f1_fisher3d');

fig = figure('Visible', 'off', 'Position', [0 0 1000 500]);          % overlapping densities, one axis
sty = {'-', '--', ':', '-.'};  hold on;  lg = {};
for j = 1:4
    [xr, dr] = kde(Zall(y == 1, top(j)), 200);  [xb, db] = kde(Zall(y == 0, top(j)), 200);
    plot(xr, dr, sty{j}, 'Color', CLR_ROAD, 'LineWidth', 1.8);
    plot(xb, db, sty{j}, 'Color', CLR_BLD, 'LineWidth', 1.8);
    lg = [lg, {[names{top(j)} ' road'], [names{top(j)} ' building']}]; %#ok<AGROW>
end
xlabel('standardised value (z)');  ylabel('density');  legend(lg, 'Location', 'northeastoutside');
title('Class densities of the four top Fisher features');
saveFig(fig, RESULTS_DIR, 'f2_overlap');

fig = figure('Visible', 'off', 'Position', [0 0 1100 420]);          % patch size and purity
subplot(1, 2, 1);  plotCI(PP(1:3, 1), PP(1:3, 7:9), 'patch size (px)');
subplot(1, 2, 2);  plotCI(PP([4 2 5 6], 2), PP([4 2 5 6], 7:9), 'purity');
saveFig(fig, RESULTS_DIR, 'f3_patch_purity');

fig = figure('Visible', 'off', 'Position', [0 0 1100 450]);          % models + k curve
subplot(1, 2, 1);  bar(R(:, 1), 'FaceColor', [0.6 0.6 0.8]);  hold on
errorbar(1:nM, R(:, 1), R(:, 1) - R(:, 2), R(:, 3) - R(:, 1), 'k.', 'LineWidth', 1.2);
set(gca, 'XTickLabel', MODELS, 'XTickLabelRotation', 30);  ylim([0.8 1]);  ylabel('accuracy (95% Wilson CI)');
subplot(1, 2, 2);  errorbar(K_GRID, meanOf2(KC), sdOf2(KC), 'o-', 'LineWidth', 1.5);
xlabel('features kept (Fisher order, redundancy removed)');  ylabel('CV accuracy, linear SVM');  grid on
saveFig(fig, RESULTS_DIR, 'f4_models');

fig = figure('Visible', 'off', 'Position', [0 0 600 550]);  hold on   % ROC
for m = 1:nM
    [fp, tp] = rocCurve(SC(:, m), y);  plot(fp, tp, 'LineWidth', 1.4);
end
plot([0 1], [0 1], 'k:');  xlabel('false positive rate');  ylabel('true positive rate');
legend(MODELS, 'Location', 'southeast');  title('ROC, out-of-fold scores');
saveFig(fig, RESULTS_DIR, 'f5_roc');

fig = figure('Visible', 'off', 'Position', [0 0 1200 400 * numel(mapShow)]);   % maps
for j = 1:numel(mapShow)
    ms = mapShow{j};  Lr = double(ms{2});
    T = reshape(COL6(Lr(:), :) / 255, [size(Lr) 3]);
    O = double(ms{1}) / 255;  m3 = repmat(ms{3}, [1 1 3]);
    O(m3) = 0.5 * O(m3) + 0.5 * reshape(myRepmat(CLR_ROAD, mySum(ms{3}(:)), 1), [], 1);
    subplot(numel(mapShow), 3, 3 * j - 2);  image(ms{1});  axis image off;  title('image');
    subplot(numel(mapShow), 3, 3 * j - 1);  image(T);  axis image off;  title('true classes');
    subplot(numel(mapShow), 3, 3 * j);  image(O);  axis image off;
    title(sprintf('predicted road, IoU %.2f (road+bld) / %.2f (all)', ms{4}));
end
saveFig(fig, RESULTS_DIR, 'f6_maps');
xaiStage(FEAT, y, foldOf, chR, names, SEED, RESULTS_DIR, CLR_ROAD, CLR_BLD);
save(fullfile(RESULTS_DIR, 'final.mat'), 'FEAT', 'y', 'src', 'foldOf', 'PP', 'ST', 'FS', 'R', 'MC', 'SC', 'chL', 'chR', 'selCount', 'KC', 'MP', 'names', 'MODELS');
fprintf('All done in %.0f s. Results in %s\n', toc, RESULTS_DIR);
end

%% =====================================================================
%%                     final-stage helpers
%% =====================================================================
function cand = candidates(Ls, valid, P, minPur, ROAD, BUILDING)
% Every PxP patch whose dominant class is road or building with share >= minPur.
% Rows: [image, row, col, class, purity], in the same order as the mid-term scan.
cand = zeros(0, 5);
for i = reshape(myFind(valid), 1, [])
    F = patchFractions(double(Ls{i}), P, 6);
    for r = 1:size(F, 1)
        for q = 1:size(F, 2)
            [best, cls] = maxOf(squeeze(F(r, q, :))');
            if best >= minPur && (cls == ROAD || cls == BUILDING)
                cand(end + 1, :) = [i, (r - 1) * P + 1, (q - 1) * P + 1, cls, best]; %#ok<AGROW>
            end
        end
    end
end
end

function [sel, y, src, nAv] = sampleBalanced(cand, n, seed, ROAD, BUILDING, nImg)
% Mid-term rule: buildings only from images that also give road patches.
roadIdx = myFind(cand(:, 4) == ROAD)';
hasRoad = false(1, nImg);  hasRoad(cand(roadIdx, 1)) = true;
bldIdx  = myFind(cand(:, 4) == BUILDING & hasRoad(cand(:, 1))')';
nAv = [numel(roadIdx), numel(bldIdx)];
n = myMin(n, myMin(nAv(1), nAv(2)));
pr = lcgShuffle(numel(roadIdx), seed);  pb = lcgShuffle(numel(bldIdx), seed + 1);
sel = [roadIdx(pr(1:n)), bldIdx(pb(1:n))];
y = [ones(n, 1); zeros(n, 1)];  src = cand(sel, 1);
end

function [FEAT, X] = patchFeatures(dataDir, cand, sel, P)
N = numel(sel);  src = cand(sel, 1);  X = zeros(P, P, 3, N, 'uint8');
for i = reshape(uniqueInts(src), 1, [])
    I = imread(fullfile(dataDir, 'images', sprintf('image%04d.jpg', i)));
    for j = myFind(src == i)'
        r0 = cand(sel(j), 2);  c0 = cand(sel(j), 3);
        X(:, :, :, j) = I(r0:r0 + P - 1, c0:c0 + P - 1, :);
    end
end
FEAT = zeros(N, 34);
parfor j = 1:N
    FEAT(j, :) = extractFeatures(X(:, :, :, j));
end
end

function foldOf = imageFolds(src, K, seed)
% Whole source images go round-robin into K folds (mid-term rule, seed + 2).
imgs = uniqueInts(src);  po = lcgShuffle(numel(imgs), seed);
foldOf = zeros(numel(src), 1);
for k = 1:numel(imgs)
    foldOf(src == imgs(po(k))) = myMod(k - 1, K) + 1;
end
end

function J = fisherScore(F, y)
% J_f = (mean_road - mean_bld)^2 / (var_road + var_bld)
a = F(y == 1, :);  b = F(y == 0, :);
ma = mySum(a, 1) / size(a, 1);  mb = mySum(b, 1) / size(b, 1);
va = mySum((a - ma) .^ 2, 1) / (size(a, 1) - 1);  vb = mySum((b - mb) .^ 2, 1) / (size(b, 1) - 1);
J = (ma - mb) .^ 2 ./ (va + vb + EPS());
end

function keep = selectFeatures(Z, y, k)
% Walk the features in Fisher order and keep one only if its |correlation| with
% every feature already kept is below 0.95 (drops redundant attributes).
order = descendingOrder(fisherScore(Z, y));
Zs = zscore(Z);  C = (Zs' * Zs) / (size(Zs, 1) - 1);
keep = [];
for j = order(:)'
    if isempty(keep) || myMax(myAbs(C(j, keep))) < 0.95, keep(end + 1) = j; end %#ok<AGROW>
    if numel(keep) == k, break; end
end
end

function [s, keep] = linSel(Ztr, ytr, Zte, g)
% g = [features kept, lambda]
keep = selectFeatures(Ztr, ytr, g(1));
s = svmL(Ztr(:, keep), ytr, Zte(:, keep), g(2));
end

function s = svmL(Ztr, ytr, Zte, LAM)
% svmScore from the mid-term with the penalty lambda as an argument.
t = 2 * ytr - 1;  n = size(Ztr, 1);
w = zeros(size(Ztr, 2), 1);  b = 0;  wa = w;  ba = 0;  na = 0;
for it = 1:2000
    act = t .* (Ztr * w + b) < 1;
    gw = LAM * w - Ztr(act, :)' * t(act) / n;
    gb = -mySum(t(act)) / n;
    eta = 0.5 / mySqrt(it);
    w = w - eta * gw;  b = b - eta * gb;
    if it > 1000, wa = wa + w;  ba = ba + b;  na = na + 1; end
end
s = Zte * (wa / na) + ba / na;
end

function s = rbfP(Ztr, ytr, Zte, g)
% rbfSvmScore from the mid-term with lambda = g(1)/n and width = g(2) x median distance.
s = rbfPredict(rbfFit(Ztr, ytr, g), Zte);
end

function M = rbfFit(Ztr, ytr, g)
% Kernel Pegasos on K(x, x') = exp(-|x - x'|^2 / (2 sigma^2)); the averaged second
% half of the iterates is kept, so the model can be reused (XAI stage).
n = size(Ztr, 1);  t = 2 * ytr - 1;  LAM = g(1) / n;
[K, sig, sq] = rbfKernel(Ztr, g(2));
beta = zeros(n, 1);  b = 0;  ba = beta;  bb = 0;  na = 0;
for it = 1:3000
    act = t .* (K * beta + b) < 1;
    eta = 1 / (LAM * it);
    beta = (1 - eta * LAM) * beta + eta / n * (t .* act);
    b = b + 0.5 / mySqrt(it) * mySum(t(act)) / n;
    if it > 1500, ba = ba + beta;  bb = bb + b;  na = na + 1; end
end
M = struct('Z', Ztr, 'sq', sq, 'a', ba / na, 'b', bb / na, 'sig', sig);
end

function [K, sig, sq] = rbfKernel(Z, mult)
% Gram matrix K_ij = exp(-|z_i - z_j|^2 / (2 sigma^2)), sigma = mult x the median
% distance between training patches (every 4th patch, to keep it cheap).
n = size(Z, 1);  sq = mySum(Z .^ 2, 2);
D2 = myMax(sq + sq' - 2 * (Z * Z'), 0);
sub = 1:4:n;
Ds = mySqrt(D2(sub, sub));  Ds = Ds(upperMask(numel(sub)));
sig = mult * quantileOf(mySort(Ds), 0.5);
K = myExp(-D2 / (2 * sig ^ 2));
end

function s = rbfPredict(M, Zte)
% Decision value s(x) = sum_i a_i K(x_i, x) + b; s > 0 means road.
s = zeros(size(Zte, 1), 1);
for c0 = 1:4000:size(Zte, 1)                       % chunks keep memory small on big maps
    c1 = myMin(c0 + 3999, size(Zte, 1));
    sq2 = mySum(Zte(c0:c1, :) .^ 2, 2);
    s(c0:c1) = myExp(-myMax(sq2 + M.sq' - 2 * (Zte(c0:c1, :) * M.Z'), 0) / (2 * M.sig ^ 2)) * M.a + M.b;
end
end

function xaiStage(FEAT, y, foldOf, chR, names, seed, out, cr, cb)
% XAI on the final models, same image-grouped folds (Week 1 methods, as in the mid-term).
%  (1) Permutation importance (model-agnostic): accuracy lost on the test fold when one
%      feature is shuffled, mean of N_REP shuffles. Done for the white-box logistic
%      regression AND the tuned RBF SVM, the most accurate but black-box model.
%  (2) White-box weights: logistic regression on all patches; w_j per SD and the odds
%      ratio exp(w_j) (how many times the road odds change per +1 SD of feature j).
%  (3) Partial dependence of the RBF SVM: PD_j(v) = share of test patches called road
%      when feature j is set to v (in SD) for every patch, the other features unchanged.
%  (4) Counterfactuals for every out-of-fold error. Logistic regression: the smallest
%      one-feature change to the boundary, dz_j = -s / w_j with s = b + w'z (closed form).
%      RBF SVM: no closed form, so each feature is moved along a grid of 0.1 SD steps
%      (up to 4 SD) until the decision flips.
N_REP = 5;  LAMBDA = 0.05;  [N, nF] = size(FEAT);  K = maxOf(foldOf');
PI = zeros(K, nF, 2);  sLR = zeros(N, 1);  sRB = zeros(N, 1);
LRk = cell(1, K);  RBk = cell(1, K);  Zk = cell(1, K);
for k = 1:K
    tr = foldOf ~= k;  te = ~tr;  yt = y(te) == 1;
    [Ztr, Zte] = standardiseTrainTest(FEAT(tr, :), FEAT(te, :));
    LRk{k} = trainLogReg(Ztr, y(tr), LAMBDA);
    RBk{k} = rbfFit(Ztr, y(tr), chR(k, :));  Zk{k} = Zte;
    sLR(te) = logit(LRk{k}, Zte);  sRB(te) = rbfPredict(RBk{k}, Zte);
    a0 = [meanOf(double((sLR(te) > 0) == yt)), meanOf(double((sRB(te) > 0) == yt))];
    for f = 1:nF
        for r = 1:N_REP
            Zp = Zte;  Zp(:, f) = Zte(lcgShuffle(mySum(te), seed + 1000 * k + 10 * f + r), f);
            PI(k, f, 1) = PI(k, f, 1) + (a0(1) - meanOf(double((logit(LRk{k}, Zp) > 0) == yt))) / N_REP;
            PI(k, f, 2) = PI(k, f, 2) + (a0(2) - meanOf(double((rbfPredict(RBk{k}, Zp) > 0) == yt))) / N_REP;
        end
    end
end
PIm = [mySum(PI(:, :, 1), 1); mySum(PI(:, :, 2), 1)] / K;      % 2 x nF
rho = spearman(PIm(1, :), PIm(2, :));

% (2) global white-box model
mdl = trainLogReg(FEAT, y, LAMBDA);

% (3) partial dependence for the two most important RBF features
oR = descendingOrder(PIm(2, :));  top2 = oR(1:2);
G = (-25:25) / 10;  PD = zeros(2, numel(G));
for q = 1:2
    for k = 1:K
        for v = 1:numel(G)
            Zp = Zk{k};  Zp(:, top2(q)) = G(v);
            PD(q, v) = PD(q, v) + mySum(double(rbfPredict(RBk{k}, Zp) > 0)) / N;
        end
    end
end

% (4) counterfactuals for the errors of both models
CF = zeros(2, nF);  CFd = cell(2, nF);  nErr = [0 0];
G4 = [-(1:40), 1:40] / 10;
for k = 1:K
    te = myFind(foldOf == k);  Zte = Zk{k};
    w = LRk{k}.w' ./ LRk{k}.sd;                                % logit slope per raw z unit
    for i = 1:numel(te)
        if (sLR(te(i)) > 0) ~= (y(te(i)) == 1)                 % logistic regression error
            dz = -sLR(te(i)) ./ w;  dz(myAbs(w) < 1e-3) = inf;
            [d, f] = maxOf(-myAbs(dz));
            CF(1, f) = CF(1, f) + 1;  CFd{1, f}(end + 1) = -d;  nErr(1) = nErr(1) + 1;
        end
        if (sRB(te(i)) > 0) ~= (y(te(i)) == 1)                 % RBF SVM error
            best = [inf 0];
            for f = 1:nF
                Zp = myRepmat(Zte(i, :), numel(G4), 1);  Zp(:, f) = Zp(:, f) + G4';
                flip = myFind((rbfPredict(RBk{k}, Zp) > 0) ~= (sRB(te(i)) > 0));
                if ~isempty(flip)
                    d = -maxOf(-myAbs(G4(flip)));
                    if d < best(1), best = [d f]; end
                end
            end
            nErr(2) = nErr(2) + 1;
            if best(2) > 0
                CF(2, best(2)) = CF(2, best(2)) + 1;  CFd{2, best(2)}(end + 1) = best(1);
            end
        end
    end
end

fid = fopen(fullfile(out, 'xai_importance.csv'), 'w');
fprintf(fid, 'feature,lr_weight_per_sd,odds_ratio,perm_lr_mean,perm_lr_min,perm_lr_max,perm_rbf_mean,perm_rbf_min,perm_rbf_max\n');
for f = 1:nF
    fprintf(fid, '%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', names{f}, mdl.w(f), myExp(mdl.w(f)), ...
            PIm(1, f), -maxOf(-PI(:, f, 1)'), maxOf(PI(:, f, 1)'), PIm(2, f), -maxOf(-PI(:, f, 2)'), maxOf(PI(:, f, 2)'));
end
fclose(fid);
fid = fopen(fullfile(out, 'xai_counterfactuals.csv'), 'w');
fprintf(fid, 'model,errors,feature,times_smallest,median_shift_sd\n');
mn = {'logistic_regression', 'rbf_svm_tuned'};
for m = 1:2
    for f = reshape(descendingOrder(CF(m, :)), 1, [])
        if CF(m, f) == 0, break; end
        fprintf(fid, '%s,%d,%s,%d,%.3f\n', mn{m}, nErr(m), names{f}, CF(m, f), quantileOf(mySort(CFd{m, f}), 0.5));
    end
end
fclose(fid);
writeTable(fullfile(out, 'xai_pdp.csv'), ['z,' names{top2(1)} ',' names{top2(2)}], [G', PD']);
oL = descendingOrder(PIm(1, :));
fprintf('XAI: top permutation features LR %s, %s, %s | RBF %s, %s, %s | Spearman rho %.2f\n', ...
        names{oL(1:3)}, names{oR(1:3)}, rho);
fprintf('XAI: errors LR %d, RBF %d (%d without a one-feature flip within 4 SD)\n', nErr, nErr(2) - mySum(CF(2, :)));

% Figure 8: (a) permutation importance of both models, (b) white-box weights,
% (c) partial dependence of the RBF SVM, (d) counterfactual features of the errors.
fig = figure('Visible', 'off', 'Position', [0 0 1300 900]);
u = oR(1:10);
subplot(2, 2, 1);  barh([PIm(1, u(10:-1:1)); PIm(2, u(10:-1:1))]');
set(gca, 'YTick', 1:10, 'YTickLabel', names(u(10:-1:1)), 'TickLabelInterpreter', 'none');
legend({'logistic regression', 'RBF SVM tuned'}, 'Location', 'southeast');
xlabel('accuracy lost when shuffled');  title(sprintf('(a) Permutation importance, Spearman \\rho = %.2f', rho));
ow = descendingOrder(myAbs(mdl.w'));  u = ow(1:10);  subplot(2, 2, 2);  hold on
for r = 1:10
    f = u(11 - r);  if mdl.w(f) > 0, c = cr; else, c = cb; end
    barh(r, mdl.w(f), 'FaceColor', c);
end
set(gca, 'YTick', 1:10, 'YTickLabel', names(u(10:-1:1)), 'TickLabelInterpreter', 'none');
xlabel('weight per SD (+ road, - building)');  title('(b) White-box weights, logistic regression');
subplot(2, 2, 3);  plot(G, PD(1, :), '-', G, PD(2, :), '--', 'LineWidth', 1.8);  grid on
legend(names(top2), 'Interpreter', 'none', 'Location', 'best');
xlabel('feature value set for every patch (z)');  ylabel('share of patches called road');
title('(c) Partial dependence, RBF SVM tuned');
oc = descendingOrder(mySum(CF, 1));  u = oc(1:8);
subplot(2, 2, 4);  barh(CF(:, u(8:-1:1))');
set(gca, 'YTick', 1:8, 'YTickLabel', names(u(8:-1:1)), 'TickLabelInterpreter', 'none');
legend({sprintf('logistic regression (%d errors)', nErr(1)), sprintf('RBF SVM tuned (%d errors)', nErr(2))}, 'Location', 'southeast');
xlabel('errors fixed by the smallest change of this feature');  title('(d) Counterfactuals for the errors');
saveFig(fig, out, 'f7_xai');
end

function s = logit(mdl, Z)
% Log-odds of road for the logistic regression; s > 0 means road.
s = ((Z - mdl.mu) ./ mdl.sd) * mdl.w + mdl.b;
end

function r = spearman(a, b)
% Spearman rank correlation: Pearson correlation of the ranks (no ties expected).
n = numel(a);  ra = zeros(1, n);  rb = zeros(1, n);
ra(descendingOrder(a)) = 1:n;  rb(descendingOrder(b)) = 1:n;
ra = ra - meanOf(ra);  rb = rb - meanOf(rb);
r = mySum(ra .* rb) / mySqrt(mySum(ra .^ 2) * mySum(rb .^ 2));
end

function best = tuneGrid(fun, Z, y, fold, G)
% Inner grouped CV: each inner fold held out once; the row of G with the most
% correct inner predictions wins (ties -> first row).
fs = uniqueInts(fold);  hits = zeros(1, size(G, 1));
for a = 1:numel(fs)
    tr = fold ~= fs(a);  te = ~tr;
    for g = 1:size(G, 1)
        hits(g) = hits(g) + mySum((fun(Z(tr, :), y(tr), Z(te, :), G(g, :)) > 0) == (y(te) == 1));
    end
end
[~, i] = maxOf(hits);
best = G(i, :);
end

function G = gridOf(a, b)
G = zeros(numel(a) * numel(b), 2);  r = 0;
for i = 1:numel(a)
    for j = 1:numel(b)
        r = r + 1;  G(r, :) = [a(i) b(j)];
    end
end
end

function [Z, F0, mu, sd] = standardiseKeep(F)
% z-score with the mean and sd kept, to apply to new windows later.
n = size(F, 1);  mu = mySum(F, 1) / n;
sd = mySqrt(mySum((F - mu) .^ 2, 1) / (n - 1));  sd(sd == 0) = 1;
Z = (F - mu) ./ sd;  F0 = F;
end

function m = meanOf2(A)
m = mySum(A, 1) / size(A, 1);
end

function s = sdOf2(A)
s = mySqrt(mySum((A - meanOf2(A)) .^ 2, 1) / (size(A, 1) - 1));
end

function plotCI(x, A, lab)
% A = [accuracy, CI low, CI high]
errorbar(1:numel(x), A(:, 1), A(:, 1) - A(:, 2), A(:, 3) - A(:, 1), 'o-', 'LineWidth', 1.5);
set(gca, 'XTick', 1:numel(x), 'XTickLabel', x);  xlabel(lab);  ylabel('RBF SVM accuracy (95% CI)');
ylim([0.8 1]);  grid on
end

function writeTable(file, header, A)
fid = fopen(file, 'w');  fprintf(fid, '%s\n', header);
for r = 1:size(A, 1), fprintf(fid, '%s\n', sprintf('%.6g,', A(r, :))); end
fclose(fid);
end

%% =====================================================================
%%   Extras: ADS_final('extra'), ('selftest') and ('demo')
%% =====================================================================
function extraStage(C)
% Runs the extras on the saved final sample. Order: (1) re-label masks and rebuild
% the main sample (checked against final.mat), (2) third "other" class and 3-class
% maps, (3) image bootstrap and repeated seeds, (4) exact SVM by SMO, (5) SHAP
% explanation map, (6) damage flag, (7) full-data models for the demo.
out = fullfile(C.out, 'extra');  if ~exist(out, 'dir'), mkdir(out); end
S = load(fullfile(C.out, 'final.mat'));
t0 = tic;
nImg = 203;  Ls = cell(1, nImg);  valid = true(1, nImg);
for i = 1:nImg
    [L, ex] = labelMask(imread(fullfile(C.dataDir, 'masks', sprintf('mask%04d.png', i))), C.COL6);
    Ls{i} = uint8(L);  valid(i) = ex >= 0.5;
end
cand = candidates(Ls, valid, C.P, 0.5, C.ROAD, C.BUILDING);
cand = cand(cand(:, 5) >= C.pur, :);
[sel, y, src] = sampleBalanced(cand, C.n, C.seed, C.ROAD, C.BUILDING, nImg);
[FEAT, X] = patchFeatures(C.dataDir, cand, sel, C.P);
fprintf('CHECK main sample: same images %d, max |feature diff| %.2g (%.0f s)\n', ...
        isequal(src, S.src), myMax(myMax(myAbs(FEAT - S.FEAT))), toc(t0));
TH = [0.5 0 0 0 0 0.5];

% ---------------- (2) third class: "other" = land, vegetation, water
imgs = uniqueInts(S.src);
candO = otherCandidates(Ls, imgs, C.P, C.pur);
nO = myMin(C.n, size(candO, 1));
if nO < C.n, fprintf('  only %d "other" patches available (wanted %d)\n', nO, C.n); end
po = lcgShuffle(size(candO, 1), C.seed + 7);  selO = po(1:nO);
FO = patchFeatures(C.dataDir, candO, selO, C.P);
srcO = candO(selO, 1);  foldO = zeros(nO, 1);
for j = 1:nO, foldO(j) = S.foldOf(myFind(S.src == srcO(j), 1)); end
F3 = [S.FEAT; FO];  y3 = [S.y; 2 * ones(nO, 1)];  fold3 = [S.foldOf; foldO];
isO = double(y3 == 2);  s1 = zeros(numel(y3), 1);  s2 = s1;  ch1 = zeros(C.K, 2);
for k = 1:C.K
    tr = fold3 ~= k;  te = ~tr;  trRB = tr & isO == 0;
    [Ztr, Zte] = standardiseTrainTest(F3(tr, :), F3(te, :));
    ch1(k, :) = tuneGrid(@rbfP, Ztr, isO(tr), fold3(tr), C.GR);
    s1(te) = rbfP(Ztr, isO(tr), Zte, ch1(k, :));
    [Z2tr, Z2te] = standardiseTrainTest(F3(trRB, :), F3(te, :));
    s2(te) = rbfP(Z2tr, y3(trRB), Z2te, S.chR(k, :));
end
pred3 = 2 * (s1 > 0) + (s1 <= 0 & s2 > 0);
CM3 = zeros(3);
for a = 0:2, for b = 0:2, CM3(a + 1, b + 1) = mySum(double(y3 == a & pred3 == b)); end, end
n3 = numel(y3);  ok3 = mySum(double(pred3 == y3));  [lo3, hi3] = wilsonCI(ok3, n3);
fprintf('Third class: %d other patches, 3-class accuracy %.3f (95%% CI %.3f-%.3f)\n', nO, ok3 / n3, lo3, hi3);
fprintf('CHECK stage 2 equals the final tuned RBF on the 800 patches: max |diff| %.2g\n', ...
        myMax(myAbs(s2(1:numel(S.y)) - S.SC(:, 5))));
writeTable(fullfile(out, 'third_class_confusion.csv'), 'pred_building,pred_road,pred_other', CM3);
writeTable(fullfile(out, 'third_class.csv'), 'n_other,accuracy,ci_low,ci_high,stage1_lambda_mult,stage1_sigma_mult', ...
           [nO * ones(C.K, 1), ok3 / n3 * ones(C.K, 1), lo3 * ones(C.K, 1), hi3 * ones(C.K, 1), ch1]);

% 3-class maps on the same held-out images as Table 6
MP2 = zeros(0, 6);  MP3 = zeros(0, 6);  first = [];
for r = 1:size(S.MP, 1)
    i = S.MP(r, 1);  k = S.foldOf(myFind(S.src == i, 1));
    tr = S.foldOf ~= k;  tr3 = fold3 ~= k;
    [Z2, ~, mu2, sd2] = standardiseKeep(S.FEAT(tr, :));
    M2 = rbfFit(Z2, S.y(tr), S.chR(k, :));
    [Z1, ~, mu1, sd1] = standardiseKeep(F3(tr3, :));
    M1 = rbfFit(Z1, isO(tr3), ch1(k, :));
    [I, Lr, rr, cc, Fw] = mapWindows(C, i, Ls{i});
    w2 = rbfPredict(M2, (Fw - mu2) ./ sd2) > 0;
    w3 = w2 & rbfPredict(M1, (Fw - mu1) ./ sd1) <= 0;
    MP2(end + 1, :) = [i, mapMetrics(paintWindows(w2, rr, cc, size(Lr), C.P), Lr, C.ROAD, C.BUILDING)]; %#ok<AGROW>
    MP3(end + 1, :) = [i, mapMetrics(paintWindows(w3, rr, cc, size(Lr), C.P), Lr, C.ROAD, C.BUILDING)]; %#ok<AGROW>
    if isempty(first), first = struct('I', I, 'rr', rr, 'cc', cc, 'Z', (Fw - mu2) ./ sd2, 'w', w2, 'M', M2); end
end
fprintf('CHECK 2-class maps equal Table 6: max |diff| %.2g\n', myMax(myMax(myAbs(MP2(:, 2:5) - S.MP(:, 3:6)))));
writeTable(fullfile(out, 'maps_3class.csv'), 'image,iou_road_rb,iou_road_all,precision_all,recall_all,frac_other', MP3);
fprintf('Maps (mean of %d images)   IoU r+b   IoU all   precision   recall\n', size(MP3, 1));
fprintf('  2 classes               %.3f     %.3f     %.3f       %.3f\n', meanOf2(MP2(:, 2:5)));
fprintf('  3 classes (two-stage)   %.3f     %.3f     %.3f       %.3f\n', meanOf2(MP3(:, 2:5)));

% ---------------- (3) image bootstrap and repeated seeds
ok = (S.SC >= TH) == (S.y == 1);
nI = numel(imgs);  cnt = zeros(nI, 3);
for a = 1:nI
    m = S.src == imgs(a);  cnt(a, :) = [mySum(double(m)), mySum(double(ok(m, 5))), mySum(double(ok(m, 6)))];
end
B = 2000;  st = zeros(B, 2);  sd = C.seed + 9;
for b = 1:B
    [ix, sd] = lcgDraw(nI, nI, sd);
    T = mySum(cnt(ix, :), 1);
    st(b, :) = [T(2) / T(1), (T(2) - T(3)) / T(1)];
end
qa = [quantileOf(mySort(st(:, 1)), 0.025), quantileOf(mySort(st(:, 1)), 0.975)];
qd = [quantileOf(mySort(st(:, 2)), 0.025), quantileOf(mySort(st(:, 2)), 0.975)];
pB = mySum(double(st(:, 2) <= 0)) / B;
writeTable(fullfile(out, 'bootstrap.csv'), 'acc_rbf_low,acc_rbf_high,gain_vs_rf_low,gain_vs_rf_high,share_gain_le_0', [qa, qd, pB]);
fprintf('Image bootstrap (%d images, B = %d): RBF accuracy %.3f-%.3f; gain over RF %.3f-%.3f (share <= 0: %.3f)\n', ...
        nI, B, qa, qd, pB);
seeds = C.seed + 2 + [0 11 22 33 44];  AS = zeros(numel(seeds), 3);
for q = 1:numel(seeds)
    fq = imageFolds(S.src, C.K, seeds(q));  a5 = zeros(numel(S.y), 1);  a6 = a5;
    for k = 1:C.K
        tr = fq ~= k;  te = ~tr;
        [Ztr, Zte] = standardiseTrainTest(S.FEAT(tr, :), S.FEAT(te, :));
        a5(te) = rbfP(Ztr, S.y(tr), Zte, tuneGrid(@rbfP, Ztr, S.y(tr), fq(tr), C.GR));
        a6(te) = forestScore(Ztr, S.y(tr), Zte, 200, 6, C.seed + 10 + k);
    end
    AS(q, :) = [seeds(q), meanOf(double((a5 > 0) == (S.y == 1))), meanOf(double((a6 >= 0.5) == (S.y == 1)))];
    fprintf('  fold seed %d: tuned RBF %.3f, RF %.3f (%.0f s)\n', AS(q, :), toc(t0));
end
writeTable(fullfile(out, 'seeds.csv'), 'fold_seed,acc_rbf_tuned,acc_rf', AS);

% ---------------- (4) exact SVM by SMO against Pegasos, same folds and settings
SM = zeros(C.K, 7);  sSMO = zeros(numel(S.y), 1);
for k = 1:C.K
    tr = S.foldOf ~= k;  te = ~tr;
    [Ztr, Zte] = standardiseTrainTest(S.FEAT(tr, :), S.FEAT(te, :));
    tic;  M = smoFit(Ztr, S.y(tr), 1 / S.chR(k, 1), S.chR(k, 2), 1e-3, 200000);  tS = toc;
    sSMO(te) = rbfPredict(M, Zte);
    SM(k, :) = [k, meanOf(double((sSMO(te) > 0) == (S.y(te) == 1))), ...
                meanOf(double((S.SC(te, 5) > 0) == (S.y(te) == 1))), M.nSV, M.iters, M.gap, tS];
end
writeTable(fullfile(out, 'smo_vs_pegasos.csv'), 'fold,acc_smo,acc_pegasos,support_vectors,iterations,kkt_gap,seconds', SM);
fprintf('SMO: pooled accuracy %.3f (Pegasos %.3f), %d-%d support vectors, max KKT gap %.1e\n', ...
        meanOf(double((sSMO > 0) == (S.y == 1))), S.R(5, 1), -maxOf(-SM(:, 4)'), maxOf(SM(:, 4)'), maxOf(SM(:, 6)'));

% ---------------- (5) SHAP explanation map for the first map image
fam = featureFamilies(S.names);
road = myFind(first.w);  nF = size(S.FEAT, 2);  PH = zeros(numel(road), nF);
for j = 1:numel(road)
    PH(j, :) = shapRBF(first.M, first.Z(road(j), :), zeros(1, nF), 50, C.seed + 100 * j);
end
if ~isempty(road)
    f0 = rbfPredict(first.M, zeros(1, nF));  fz = rbfPredict(first.M, first.Z(road, :));
    fprintf('CHECK SHAP adds up: max |sum(phi) - (f(z) - f(bg))| %.2g\n', myMax(myAbs(mySum(PH, 2) - (fz - f0))));
end
shapMap(first, PH, fam, C.P, out);

% ---------------- (6) damage flag on held-out road patches
DF = damageFlag(S, X, C);
writeTable(fullfile(out, 'damage_flag.csv'), 'n_road_patches,flag_clean,flag_damaged,recall_clean,recall_damaged', DF);
fprintf('Damage flag: %d held-out road patches; flagged clean %.3f, damaged %.3f; road recall clean %.3f, damaged %.3f\n', DF);

% ---------------- (7) full-data models for the demo
[Z1, ~, mu1, sd1] = standardiseKeep(F3);  M1 = rbfFit(Z1, isO, modeRow(ch1));
[Z2, ~, mu2, sd2] = standardiseKeep(S.FEAT);  M2 = rbfFit(Z2, S.y, modeRow(S.chR));
img = S.MP(1, 1);  names = S.names;
save(fullfile(out, 'models.mat'), 'mu1', 'sd1', 'M1', 'mu2', 'sd2', 'M2', 'img', 'names');
fprintf('Extras done in %.0f s. Results in %s\n', toc(t0), out);
end

function cand = otherCandidates(Ls, imgs, P, pur)
% Pure land, vegetation or water windows (COL6 codes 2, 4, 5) from the given images.
cand = zeros(0, 5);
for i = reshape(imgs, 1, [])
    F = patchFractions(double(Ls{i}), P, 6);
    for r = 1:size(F, 1)
        for q = 1:size(F, 2)
            [best, cls] = maxOf(squeeze(F(r, q, :))');
            if best >= pur && (cls == 2 || cls == 4 || cls == 5)
                cand(end + 1, :) = [i, (r - 1) * P + 1, (q - 1) * P + 1, cls, best]; %#ok<AGROW>
            end
        end
    end
end
end

function [I, Lr, rr, cc, Fw] = mapWindows(C, i, Lr)
% The same crop and 64 px window grid as the main map loop, with features per window.
I = imread(fullfile(C.dataDir, 'images', sprintf('image%04d.jpg', i)));
H = myMin(size(I, 1), C.mapMax);  W = myMin(size(I, 2), C.mapMax);
H = H - myMod(H, C.P);  W = W - myMod(W, C.P);
I = I(1:H, 1:W, :);  Lr = Lr(1:H, 1:W);
[rr, cc] = myMeshgrid(1:C.P:H, 1:C.P:W);  rr = rr(:);  cc = cc(:);
Fw = zeros(numel(rr), 34);  P = C.P;
parfor w = 1:numel(rr)
    Fw(w, :) = extractFeatures(I(rr(w):rr(w) + P - 1, cc(w):cc(w) + P - 1, :));
end
end

function pred = paintWindows(w, rr, cc, sz, P)
pred = false(sz);
for j = myFind(w)'
    pred(rr(j):rr(j) + P - 1, cc(j):cc(j) + P - 1) = true;
end
end

function m = mapMetrics(pred, Lr, ROAD, BUILDING)
% [IoU road within road+building pixels, IoU road all pixels, precision, recall]
road = Lr == ROAD;  rb = road | Lr == BUILDING;
tp = mySum(mySum(double(pred & road)));
m = [mySum(mySum(double(pred & road & rb))) / myMax(mySum(mySum(double((pred | road) & rb))), 1), ...
     tp / myMax(mySum(mySum(double(pred | road))), 1), ...
     tp / myMax(mySum(mySum(double(pred))), 1), tp / myMax(mySum(mySum(double(road))), 1), ...
     1 - mySum(mySum(double(rb))) / numel(Lr)];
end

function [idx, s] = lcgDraw(n, k, s)
% k integers drawn uniformly from 1..n WITH replacement, same LCG as lcgShuffle.
idx = zeros(k, 1);
for j = 1:k
    s = myMod(1103515245 * s + 12345, 2^31);
    idx(j) = myFloor(s / 2^31 * n) + 1;
end
end

function g = modeRow(G)
% Most frequent row of G (ties -> first seen).
best = 0;  g = G(1, :);
for r = 1:size(G, 1)
    c = mySum(double(myAbs(G(:, 1) - G(r, 1)) < 1e-12 & myAbs(G(:, 2) - G(r, 2)) < 1e-12));
    if c > best, best = c;  g = G(r, :); end
end
end

function M = smoFit(Z, y, C, mult, tol, maxIt)
% Exact soft-margin SVM with the RBF kernel, solved in the dual by SMO
% (Platt 1998) with the maximal-violating-pair rule (Keerthi et al. 2001):
%   min_a  f(a) = 1/2 a'Qa - 1'a,   Q_ij = t_i t_j K_ij,
%   s.t.   0 <= a_i <= C,  t'a = 0.
% KKT: with v_i = -t_i grad_i, the point is optimal when
%   max_{i in up} v_i <= min_{j in low} v_j   (up/low = indices that can still
%   move a_i up / down along t). The gap m_up - m_low is the stopping rule.
% Two-variable step on (i, j): a_i += t_i d, a_j -= t_j d keeps t'a = 0;
%   d = (m_up - m_low) / (K_ii + K_jj - 2 K_ij), clipped to the box.
% C = 1/lambda_mult matches the Pegasos objective (lambda = lambda_mult / n).
[K, sig, sq] = rbfKernel(Z, mult);
n = size(Z, 1);  t = 2 * y - 1;  a = zeros(n, 1);  G = -ones(n, 1);
it = 0;  gap = inf;
while it < maxIt
    it = it + 1;
    v = -t .* G;
    up = (t > 0 & a < C) | (t < 0 & a > 0);  low = (t > 0 & a > 0) | (t < 0 & a < C);
    vu = v;  vu(~up) = -inf;  [mUp, i] = maxOf(vu');
    vl = v;  vl(~low) = inf;  [mLo, j] = maxOf(-vl');  mLo = -mLo;
    gap = mUp - mLo;
    if gap < tol, break; end
    eta = myMax(K(i, i) + K(j, j) - 2 * K(i, j), 1e-12);
    if t(i) > 0, ci = C - a(i); else, ci = a(i); end
    if t(j) > 0, cj = a(j); else, cj = C - a(j); end
    d = myMin(gap / eta, myMin(ci, cj));
    a(i) = a(i) + t(i) * d;  a(j) = a(j) - t(j) * d;
    G = G + d * t .* (K(:, i) - K(:, j));
end
if gap >= tol, fprintf('  SMO stopped at the cap (%d steps), KKT gap %.2g\n', it, gap); end
M = struct('Z', Z, 'sq', sq, 'a', a .* t, 'b', (mUp + mLo) / 2, 'sig', sig, ...
           'nSV', mySum(double(a > 1e-8)), 'iters', it, 'gap', gap);
end

function phi = shapRBF(M, z, bg, nPerm, seed)
% Sampling Shapley values (Strumbelj and Kononenko 2014) for the RBF decision value.
% For a random order of the features, switch them one by one from the background bg
% to the patch z; each switch is credited to that feature. Averaged over nPerm orders.
% For every order the credits add up exactly to f(z) - f(bg).
nF = numel(z);  phi = zeros(1, nF);
for p = 1:nPerm
    o = lcgShuffle(nF, seed + p);
    Zs = myRepmat(bg, nF + 1, 1);
    for k = 1:nF, Zs(k + 1:end, o(k)) = z(o(k)); end
    f = rbfPredict(M, Zs);
    phi(o) = phi(o) + (f(2:end) - f(1:end - 1))';
end
phi = phi / nPerm;
end

function fam = featureFamilies(names)
% Feature family of each feature, for colouring the explanation map.
groups = {{'meanR', 'meanG', 'meanB', 'stdR', 'stdG', 'stdB', 'meanY', 'stdY', 'skewY', 'kurtY'}, ...
          {'gradMean', 'edgeDensity', 'orientDominance', 'orientEntropy', 'lapAbsMean', 'lapZeroCross', ...
           'hogEntropy', 'hogCellDominance', 'hogCellAgreement'}, ...
          {'glcmContrast', 'glcmEnergy', 'glcmHomogeneity', 'glcmEntropy', 'glcmCorrelation', ...
           'lowFreqRatio', 'spectralAnisotropy'}, ...
          {'otsuT', 'phaseArea', 'elongation', 'compactness', 'kapurT', 'otsu3MidShare'}, ...
          {'whiteTopHat', 'blackTopHat'}};
fam = zeros(1, numel(names));
for g = 1:numel(groups)
    for f = 1:numel(names)
        if mySum(double(strcmp(names{f}, groups{g}))) > 0, fam(f) = g; end
    end
end
if mySum(double(fam == 0)) > 0, fprintf('  WARNING: features without a family: %s\n', strjoin(names(fam == 0), ', ')); end
end

function shapMap(first, PH, fam, P, out)
% Road windows coloured by the feature family with the largest share of |SHAP|.
FAM = {'colour and brightness', 'edges and direction', 'texture', 'shape and threshold', 'morphology'};
CF = [0.85 0.37 0.01; 0.00 0.45 0.70; 0.00 0.62 0.45; 0.80 0.47 0.65; 0.94 0.89 0.26];
O = double(first.I) / 255;  road = myFind(first.w);
for j = 1:numel(road)
    sh = zeros(1, 5);
    for g = 1:5, sh(g) = mySum(myAbs(PH(j, fam == g))); end
    [~, g] = maxOf(sh);
    r = first.rr(road(j));  c = first.cc(road(j));
    for b = 1:3
        O(r:r + P - 1, c:c + P - 1, b) = 0.45 * O(r:r + P - 1, c:c + P - 1, b) + 0.55 * CF(g, b);
    end
end
fig = figure('Visible', 'off', 'Position', [0 0 1300 620]);
subplot(1, 2, 1);  image(first.I);  axis image off;  title('held-out image');
subplot(1, 2, 2);  image(O);  axis image off;  hold on
for g = 1:5, plot(nan, nan, 's', 'MarkerFaceColor', CF(g, :), 'MarkerEdgeColor', 'k', 'MarkerSize', 10); end
legend(FAM, 'Location', 'southoutside', 'Orientation', 'horizontal');
title('Why each window was called road (largest SHAP family)');
labSave(fig, out, 'x2_shap_map');
end

function DF = damageFlag(S, X, C)
% Mahalanobis distance from the clean-road training patches of each outer fold:
%   d^2 = (z - mu)' S^-1 (z - mu),  S shrunk: 0.9 S + 0.1 diag(S), inverted via Jacobi.
% Threshold = 99th percentile of the training-road d^2. Held-out road patches are
% tested clean and with synthetic damage (dark potholes and one crack).
road = myFind(S.y == 1);  nR = numel(road);  Fd = zeros(nR, size(S.FEAT, 2));
P = C.P;  seed = C.seed;
parfor j = 1:nR
    Fd(j, :) = extractFeatures(damagePatch(X(:, :, :, road(j)), P, seed + 31 * j));
end
flag = zeros(nR, 2);  rec = zeros(nR, 2);
for k = 1:C.K
    tr = S.foldOf ~= k;  te = myFind(S.foldOf(road) == k);
    [Ztr, ~, mu, sd] = standardiseKeep(S.FEAT(tr, :));
    Zr = Ztr(S.y(tr) == 1, :);  m = mySum(Zr, 1) / size(Zr, 1);  D = Zr - m;
    Sg = (D' * D) / (size(Zr, 1) - 1);  dg = Sg(1:size(Sg, 1) + 1:end);
    Sg = 0.9 * Sg;  Sg(1:size(Sg, 1) + 1:end) = dg;   % shrink off-diagonal by 10 %
    [V, lam] = jacobiEig(Sg);  Si = V * (V' ./ lam(:));      % S^-1 = V diag(1/lam) V'
    d2tr = mySum((D * Si) .* D, 2);  thr = quantileOf(mySort(d2tr), 0.99);
    M = rbfFit(Ztr, S.y(tr), S.chR(k, :));
    Zc = (S.FEAT(road(te), :) - mu) ./ sd;  Zd = (Fd(te, :) - mu) ./ sd;
    flag(te, 1) = mySum(((Zc - m) * Si) .* (Zc - m), 2) > thr;
    flag(te, 2) = mySum(((Zd - m) * Si) .* (Zd - m), 2) > thr;
    rec(te, 1) = rbfPredict(M, Zc) > 0;  rec(te, 2) = rbfPredict(M, Zd) > 0;
end
DF = [nR, mySum(flag, 1) / nR, mySum(rec, 1) / nR];
end

function out = damagePatch(rgb, P, seed)
% 3 to 6 dark elliptical potholes and one dark crack line, positions from the LCG.
I = double(rgb);  [cc, rr] = myMeshgrid(1:P, 1:P);  s = seed;
[u, s] = lcgDraw(4, 1, s);  nH = 2 + u;
for h = 1:nH
    [v, s] = lcgDraw(P - 16, 4, s);
    r0 = 8 + v(1);  c0 = 8 + v(2);  a = 3 + myMod(v(3), 6);  b = 3 + myMod(v(4), 6);
    in = ((rr - r0) / a) .^ 2 + ((cc - c0) / b) .^ 2 <= 1;
    for ch = 1:3, L = I(:, :, ch);  L(in) = 0.35 * L(in);  I(:, :, ch) = L; end
end
[v, s] = lcgDraw(P, 2, s);  %#ok<ASGLU>
for x = 1:P                                   % crack from (v1, 1) to (v2, P)
    r = myRound(v(1) + (v(2) - v(1)) * (x - 1) / (P - 1));
    for rw = myMax(1, r - 1):myMin(P, r)
        I(rw, x, :) = 0.25 * I(rw, x, :);
    end
end
out = uint8(I);
end

function selftest(out)
% Every hand-coded routine against MATLAB's own function on random inputs (seed 2026).
% Built-ins are used ONLY here, as the reference. Rows whose built-in needs a toolbox
% that is not installed are skipped and say so.
rng(2026);
x = rand(1000, 1) * 10 + 0.01;  z = randn(1000, 1) * 5;  A = randn(8);  A = A + A';
a = randn(60, 1) + 0.4;  b = randn(80, 1) * 1.5;  p = rand(200, 1);  yb = double(rand(200, 1) < 0.5);
T = {};
T(end + 1, :) = {'mySum', 'sum', mySum(z), sum(z), 1e-8};
T(end + 1, :) = {'myCumsum', 'cumsum', myCumsum(z), cumsum(z), 1e-8};
T(end + 1, :) = {'mySqrt', 'sqrt', mySqrt(x), sqrt(x), 1e-8};
T(end + 1, :) = {'myExp', 'exp', myExp(z / 5), exp(z / 5), 1e-8};
T(end + 1, :) = {'myLog', 'log', myLog(x), log(x), 1e-8};
T(end + 1, :) = {'myLog10', 'log10', myLog10(x), log10(x), 1e-8};
T(end + 1, :) = {'myAbs', 'abs', myAbs(z), abs(z), 1e-12};
T(end + 1, :) = {'myFloor', 'floor', myFloor(z), floor(z), 1e-12};
T(end + 1, :) = {'myMod', 'mod', myMod(myFloor(x * 100), 7), mod(floor(x * 100), 7), 1e-12};
T(end + 1, :) = {'maxOf', 'max', maxOf(z'), max(z), 1e-12};
T(end + 1, :) = {'mySort', 'sort', mySort(z), sort(z), 1e-12};
T(end + 1, :) = {'jacobiEig', 'eig', sortVals(A), sort(eig(A)), 1e-6};
T(end + 1, :) = {'quantileOf', 'sort+interp', quantileOf(mySort(z), 0.3), quantileRef(z, 0.3), 1e-8};
if exist('ttest2', 'file')
    [~, pr] = ttest2(a, b, 'Vartype', 'unequal');  [~, ~, lp] = welchT(a, b);
    T(end + 1, :) = {'welchT p', 'ttest2', 10 ^ lp, pr, 1e-6};
end
if exist('perfcurve', 'file')
    [~, ~, ~, aucR] = perfcurve(yb, p, 1);  [~, ~, au] = rocCurve(p, yb);
    T(end + 1, :) = {'rocCurve AUC', 'perfcurve', au, aucR, 1e-8};
end
fid = fopen(fullfile(out, 'selftest.csv'), 'w');
fprintf(fid, 'routine,reference,max_rel_error,tolerance,pass\n');
fprintf('%-14s %-10s %-12s %s\n', 'hand-coded', 'built-in', 'max error', 'result');
nP = 0;
for r = 1:size(T, 1)
    u = double(T{r, 3}(:));  w = double(T{r, 4}(:));
    e = max(abs(u - w) ./ max(1, abs(w)));  ok = numel(u) == numel(w) && e <= T{r, 5};
    nP = nP + ok;
    fprintf('%-14s %-10s %-12.2e %s\n', T{r, 1}, T{r, 2}, e, passText(ok));
    fprintf(fid, '%s,%s,%.3e,%.0e,%d\n', T{r, 1}, T{r, 2}, e, T{r, 5}, ok);
end
fclose(fid);
fprintf('SELFTEST: %d/%d passed\n', nP, size(T, 1));
end

function q = quantileRef(z, p)
% Reference with the same linear rule as quantileOf, built from built-in sort
% (MATLAB's quantile uses a different interpolation rule).
s = sort(z);  h = (numel(s) - 1) * p + 1;  lo = floor(h);
q = s(lo) + (h - lo) * (s(lo + 1) - s(lo));
end

function v = sortVals(A)
[~, lam] = jacobiEig(A);  v = mySort(lam(:));
end

function t = passText(ok)
if ok, t = 'pass'; else, t = 'FAIL'; end
end

function demoStage(dataDir, out, at)
% Click a spot on the image: the 64 px patch there is classified (other / road /
% building) and explained: the top three SHAP reasons and the smallest one-feature
% change that would flip the decision. Close the window to stop.
D = load(fullfile(out, 'extra', 'models.mat'));
I = imread(fullfile(dataDir, 'images', sprintf('image%04d.jpg', D.img)));
P = 64;
if ~isempty(at)                                   % printed check, no figure
    E = explainPatch(D, I, at(1), at(2), P);
    fprintf('DEMO at (%d, %d): %s (score %.2f); reasons: %s; flip: %s\n', at, E.cls, E.score, E.why, E.flip);
    return
end
fig = figure('Name', 'ADS demo: click a spot, close to stop', 'Position', [30 30 1000 520]);
try, theme(fig, 'light'); catch, end
ax = subplot(1, 2, 1);  image(I);  axis image off;  title('Click a spot');
while ishandle(fig)
    try, [cx, cy] = ginput(1); catch, break; end
    if isempty(cx) || ~ishandle(fig), break; end
    if ~isequal(gca, ax), continue; end           % a click outside the image
    E = explainPatch(D, I, myRound(cy), myRound(cx), P);
    clf(fig);  ax = subplot(1, 2, 1);  image(I);  axis image off;  title('Click another spot, or close the window');
    hold on;  rectangle('Position', [E.c0, E.r0, P, P], 'EdgeColor', 'y', 'LineWidth', 2);
    subplot(2, 4, 3);  image(E.patch);  axis image off;  title(sprintf('%s (%.2f)', E.cls, E.score));
    subplot(2, 4, 4);  barh(E.top(end:-1:1));  set(gca, 'YTickLabel', E.topNames(end:-1:1), 'TickLabelInterpreter', 'none');
    title('Top 3 reasons (SHAP)');
    subplot(2, 2, 4);  axis off;
    text(0, 0.6, sprintf('Reasons: %s\nWould flip if: %s', E.why, E.flip), 'Interpreter', 'none', 'FontSize', 11);
end
end

function E = explainPatch(D, I, r, c, P)
% Patch clamped inside the image, then the two-stage call and its explanation.
r0 = myMin(myMax(r - P / 2, 1), size(I, 1) - P + 1);  c0 = myMin(myMax(c - P / 2, 1), size(I, 2) - P + 1);
E.r0 = r0;  E.c0 = c0;  E.patch = I(r0:r0 + P - 1, c0:c0 + P - 1, :);
f = extractFeatures(E.patch);
z1 = (f - D.mu1) ./ D.sd1;  z2 = (f - D.mu2) ./ D.sd2;
s1 = rbfPredict(D.M1, z1);  s2 = rbfPredict(D.M2, z2);
if s1 > 0, E.cls = 'other ground';  M = D.M1;  z = z1;  E.score = s1;
elseif s2 > 0, E.cls = 'road';  M = D.M2;  z = z2;  E.score = s2;
else, E.cls = 'building';  M = D.M2;  z = z2;  E.score = s2; end
phi = shapRBF(M, z, zeros(1, numel(z)), 200, 2026);
o = descendingOrder(myAbs(phi));  E.top = phi(o(1:3));  E.topNames = D.names(o(1:3));
E.why = sprintf('%s %+.2f, %s %+.2f, %s %+.2f', D.names{o(1)}, phi(o(1)), D.names{o(2)}, phi(o(2)), D.names{o(3)}, phi(o(3)));
G = [-(1:40), 1:40] / 10;  best = [inf 0 0];
for f2 = 1:numel(z)
    Zp = myRepmat(z, numel(G), 1);  Zp(:, f2) = Zp(:, f2) + G';
    fl = myFind((rbfPredict(M, Zp) > 0) ~= (E.score > 0));
    if ~isempty(fl)
        [d, a] = maxOf(-myAbs(G(fl)));
        if -d < best(1), best = [-d f2 G(fl(a))]; end
    end
end
if best(2) > 0
    E.flip = sprintf('%s moved by %+.1f SD', D.names{best(2)}, best(3));
else
    E.flip = 'no single feature within 4 SD';
end
end

function r = myRound(x)
% Round half up (non-negative inputs here).
r = myFloor(x + 0.5);
end

%% =====================================================================
%%   Lab: ADS_final('lab') - twelve extra experiments on the finished models
%% =====================================================================
function labStage(C, only)
% Reads results_final/final.mat and never writes to it: everything goes to
% results_final/lab/. One part can be run alone, e.g. ADS_final('lab', 'tsne').
% The sample, the third-class patches and the ten map images are cached in
% lab/lab_data.mat after the first run.
try, set(groot, 'defaultFigureTheme', 'light'); catch, end
set(groot, 'defaultFigureColor', 'w');
out = fullfile(C.out, 'lab');  if ~exist(out, 'dir'), mkdir(out); end
t0 = tic;  D = labData(C, out);  fprintf('Lab data ready (%.0f s)\n', toc(t0));
PARTS = {'conformal', @labConformal; 'calibration', @labCalibration; 'surrogate', @labSurrogate; ...
         'ablation', @labAblation; 'learning', @labLearning; 'leakage', @labLeakage; ...
         'tsne', @labTsne; 'robustness', @labRobustness; 'augment', @labAugment; ...
         'graphcut', @labGraphCut; ...
         'scan', @labScan; 'shap', @labShap};
for q = 1:size(PARTS, 1)
    if ~isempty(only) && ~strcmp(only, PARTS{q, 1}), continue; end
    fprintf('\n--- %s ---\n', PARTS{q, 1});  t1 = tic;
    try
        fun = PARTS{q, 2};  fun(D);
        fprintf('(%.0f s)\n', toc(t1));
    catch err                                    % one broken part must not stop the others
        fprintf('PART FAILED: %s (%s, line %d)\n', err.message, err.stack(1).name, err.stack(1).line);
    end
end
fprintf('\nLab done in %.0f s. Results in %s\n', toc(t0), out);
end

function D = labData(C, out)
% Rebuild what final.mat does not hold: patch pixels, "other" patches with their
% out-of-fold stage-1 scores, and window features of the ten held-out map images.
S = load(fullfile(C.out, 'final.mat'));  S.y = double(S.y);  S.foldOf = double(S.foldOf);
file = fullfile(out, 'lab_data.mat');
if exist(file, 'file')
    D = load(file);
else
    nImg = 203;  Ls = cell(1, nImg);  valid = true(1, nImg);
    for i = 1:nImg
        [L, ex] = labelMask(imread(fullfile(C.dataDir, 'masks', sprintf('mask%04d.png', i))), C.COL6);
        Ls{i} = uint8(L);  valid(i) = ex >= 0.5;
    end
    cand = candidates(Ls, valid, C.P, 0.5, C.ROAD, C.BUILDING);
    cand = cand(cand(:, 5) >= C.pur, :);
    [sel, ~, src] = sampleBalanced(cand, C.n, C.seed, C.ROAD, C.BUILDING, nImg);
    [FEAT, D.X] = patchFeatures(C.dataDir, cand, sel, C.P);
    fprintf('CHECK rebuilt sample: same images %d, max |feature diff| %.2g\n', ...
            isequal(src, S.src), myMax(myMax(myAbs(FEAT - S.FEAT))));
    candO = otherCandidates(Ls, uniqueInts(S.src), C.P, C.pur);
    nO = myMin(C.n, size(candO, 1));
    po = lcgShuffle(size(candO, 1), C.seed + 7);  selO = po(1:nO);
    D.F3 = [S.FEAT; patchFeatures(C.dataDir, candO, selO, C.P)];
    srcO = candO(selO, 1);  foldO = zeros(nO, 1);
    for j = 1:nO, foldO(j) = S.foldOf(myFind(S.src == srcO(j), 1)); end
    D.isO = [zeros(numel(S.y), 1); ones(nO, 1)];  D.fold3 = [S.foldOf; foldO];
    D.s1 = zeros(numel(D.isO), 1);  D.ch1 = zeros(C.K, 2);
    for k = 1:C.K
        tr = D.fold3 ~= k;
        [Ztr, Zte] = standardiseTrainTest(D.F3(tr, :), D.F3(~tr, :));
        D.ch1(k, :) = tuneGrid(@rbfP, Ztr, D.isO(tr), D.fold3(tr), C.GR);
        D.s1(~tr) = rbfP(Ztr, D.isO(tr), Zte, D.ch1(k, :));
    end
    D.maps = cell(1, size(S.MP, 1));
    for r = 1:numel(D.maps)
        i = S.MP(r, 1);  [I, Lr, rr, cc, Fw] = mapWindows(C, i, Ls{i});
        D.maps{r} = struct('img', i, 'k', S.foldOf(myFind(S.src == i, 1)), 'I', I, 'Lr', Lr, 'rr', rr, 'cc', cc, 'Fw', Fw);
    end
    save(file, '-struct', 'D');
end
D.S = S;  D.C = C;  D.out = out;
end

function labSave(fig, folder, name)
% Light page even when MATLAB itself is in dark mode, then the usual png.
try, theme(fig, 'light'); catch, end
set(fig, 'Color', 'w');  saveFig(fig, folder, name);
end

function r = myCeil(x)
r = -myFloor(-x);
end

function p = sigmoid(s)
p = 1 ./ (1 + myExp(-s));
end

function [acc, s] = cvRbf(F, y, fold, g)
% Out-of-fold accuracy of the RBF SVM with fixed settings g.
s = zeros(numel(y), 1);
for k = reshape(uniqueInts(fold), 1, [])
    tr = fold ~= k;
    [Ztr, Zte] = standardiseTrainTest(F(tr, :), F(~tr, :));
    s(~tr) = rbfP(Ztr, y(tr), Zte, g);
end
acc = meanOf(double((s > 0) == (y == 1)));
end

% ------------------------------------------------------------ (1) conformal
function labConformal(D)
% Split conformal prediction, class by class (Vovk et al. 2005; Mondrian version).
% Nonconformity of patch x for class c:  a_c(x) = -s(x) for road, +s(x) for building.
% On the calibration patches of class c take q_c = the ceil((n + 1)(1 - alpha))-th
% smallest a_c. The prediction SET is { c : a_c(x) <= q_c }: one class = confident,
% two = "not sure", none = unlike both. If patches were exchangeable, the true class
% would be inside with probability >= 1 - alpha. Patches of one image are NOT
% exchangeable with those of another, so the coverage is measured, not assumed.
% Calibration scores for fold k come only from the other folds.
S = D.S;  s = S.SC(:, 5);  A = [-s, s];  isC = [S.y == 1, S.y == 0];
AL = [0.10 0.05 0.02 0.01];  TB = zeros(numel(AL), 9);
for a = 1:numel(AL)
    in = false(numel(s), 2);
    for k = 1:D.C.K
        te = S.foldOf == k;
        for c = 1:2
            v = mySort(A(~te & isC(:, c), c));  r = myCeil((numel(v) + 1) * (1 - AL(a)));
            q = inf;  if r <= numel(v), q = v(r); end
            in(te, c) = A(te, c) <= q;
        end
    end
    hit = (in(:, 1) & isC(:, 1)) | (in(:, 2) & isC(:, 2));  nIn = in(:, 1) + in(:, 2);
    imgs = uniqueInts(S.src);  ci = zeros(1, numel(imgs));
    for j = 1:numel(imgs), ci(j) = meanOf(double(hit(S.src == imgs(j)))); end
    TB(a, :) = [1 - AL(a), meanOf(double(hit)), meanOf(double(hit(isC(:, 1)))), meanOf(double(hit(isC(:, 2)))), ...
                meanOf(double(nIn == 1)), meanOf(double(nIn == 2)), meanOf(double(nIn == 0)), ...
                meanOf(double(hit(nIn == 1))), meanOf(double(ci >= 1 - AL(a)))];
end
writeTable(fullfile(D.out, 'conformal.csv'), ['target,coverage,coverage_road,coverage_building,' ...
    'one_class,both_classes,no_class,accuracy_when_one_class,share_images_reaching_target'], TB);
fprintf('target %.2f: coverage %.3f (road %.3f, building %.3f); sets: one %.3f, both %.3f, none %.3f; right when one %.3f; images reaching target %.2f\n', TB');
fig = figure('Visible', 'off', 'Position', [0 0 1100 420]);
subplot(1, 2, 1);  plot([0.88 1], [0.88 1], 'k:');  hold on
plot(TB(:, 1), TB(:, 2), 'o-', TB(:, 1), TB(:, 3), 's--', TB(:, 1), TB(:, 4), '^--', 'LineWidth', 1.6);
legend({'ideal', 'all', 'road', 'building'}, 'Location', 'southeast');  grid on
xlabel('coverage asked for');  ylabel('coverage on held-out images');  title('Does the guarantee hold on new images?');
subplot(1, 2, 2);  bar(TB(:, 5:7), 'stacked');  ylim([0 1.15]);
set(gca, 'XTickLabel', {'90%', '95%', '98%', '99%'});  xlabel('coverage asked for');  ylabel('share of patches');
legend({'one class', 'both: not sure', 'none: unlike both'}, 'Location', 'north', 'Orientation', 'horizontal');
title('Size of the answer');
labSave(fig, D.out, 'l1_conformal');
end

% ---------------------------------------------------------- (2) calibration
function labCalibration(D)
% Is a "90 % road" right 90 % of the time? Platt scaling p = 1/(1 + exp(-(a s + b))),
% fitted on the other folds. Brier = mean (p - y)^2; ECE = patch-weighted gap between
% confidence and frequency over ten equal bins. "Before" for an SVM is the plain
% sigmoid of its margin, which was never meant to be a probability.
S = D.S;  nM = size(S.SC, 2);  TB = zeros(nM, 5);  RL = cell(nM, 2);
for m = 1:nM
    s = S.SC(:, m);  raw = s;  if m > 1 && m < 6, raw = sigmoid(s); end
    p = zeros(numel(s), 1);
    for k = 1:D.C.K
        te = S.foldOf == k;  ab = plattFit(s(~te), S.y(~te));  p(te) = sigmoid(ab(1) * s(te) + ab(2));
    end
    [e0, RL{m, 1}] = eceOf(raw, S.y);  [e1, RL{m, 2}] = eceOf(p, S.y);
    TB(m, :) = [m, meanOf((raw - S.y) .^ 2), meanOf((p - S.y) .^ 2), e0, e1];
    fprintf('%-28s Brier %.4f -> %.4f   ECE %.4f -> %.4f\n', S.MODELS{m}, TB(m, 2:5));
end
writeTable(fullfile(D.out, 'calibration.csv'), 'model,brier_before,brier_after,ece_before,ece_after', TB);
fig = figure('Visible', 'off', 'Position', [0 0 1100 500]);  show = [1 5 6];  ttl = {'before', 'after Platt scaling'};
for h = 1:2
    subplot(1, 2, h);  plot([0 1], [0 1], 'k:');  hold on
    for m = show, R = RL{m, h};  plot(R(:, 1), R(:, 2), 'o-', 'LineWidth', 1.6); end
    legend([{'perfect'}, S.MODELS(show)], 'Location', 'northwest');  axis([0 1 0 1]);  grid on
    xlabel('predicted probability of road');  ylabel('share that is road');  title(ttl{h});
end
labSave(fig, D.out, 'l2_calibration');
end

function ab = plattFit(s, y)
% Platt (1999) by Newton's method with step halving, on s / sd(s) for stability.
% Targets (N+ + 1)/(N+ + 2) and 1/(N- + 2) instead of 1 and 0 avoid infinite slopes.
nP = mySum(y);  nN = numel(y) - nP;  t = y * (nP + 1) / (nP + 2) + (1 - y) / (nN + 2);
sc = mySqrt(meanOf((s - meanOf(s)) .^ 2));  X = [s / sc, ones(numel(s), 1)];
w = [1; 0];  L = plattLoss(X * w, t);
for it = 1:100
    p = sigmoid(X * w);  g = X' * (p - t);
    if myNorm(g) < 1e-9, break; end
    d = mySolve(X' * (X .* (p .* (1 - p))) + 1e-10 * myEye(2), g);  h = 1;
    while h > 1e-8 && plattLoss(X * (w - h * d), t) > L, h = h / 2; end
    w = w - h * d;  L = plattLoss(X * w, t);
end
ab = [w(1) / sc, w(2)];
end

function L = plattLoss(u, t)
% sum log(1 + e^u) - t u, written so that a large u cannot overflow
m = myMax(u, 0);  L = mySum(m + myLog(1 + myExp(-myAbs(u))) - t .* u);
end

function [e, R] = eceOf(p, y)
b = myMin(myFloor(p * 10), 9);  e = 0;  R = zeros(0, 3);
for j = 0:9
    in = b == j;  n = mySum(double(in));
    if n > 0
        R(end + 1, :) = [meanOf(p(in)), meanOf(y(in)), n]; %#ok<AGROW>
        e = e + n / numel(y) * myAbs(R(end, 1) - R(end, 2));
    end
end
end

% ------------------------------------------------------------ (3) surrogate
function labSurrogate(D)
% Global surrogate (XAI): a small decision tree trained to copy the RBF SVM's
% decisions, not the true labels. Fidelity = share of held-out patches where the tree
% and the SVM agree. High fidelity means the rules are a fair summary of the SVM.
S = D.S;  b = double(S.SC(:, 5) > 0);  DP = 1:6;  TB = zeros(numel(DP), 3);
P = zeros(numel(b), numel(DP));
for k = 1:D.C.K
    te = S.foldOf == k;  T = growTree(S.FEAT(~te, :), b(~te), 6, 10);
    for d = DP, P(te, d) = predictTree(T, S.FEAT(te, :), d) > 0.5; end
end
for d = DP
    TB(d, :) = [d, meanOf(double(P(:, d) == b)), meanOf(double(P(:, d) == S.y))];
end
fprintf('surrogate depth %d: copies the SVM on %.3f of held-out patches, true accuracy %.3f\n', TB');
writeTable(fullfile(D.out, 'surrogate.csv'), 'depth,fidelity_to_rbf,accuracy', TB);
T = growTree(S.FEAT, b, 3, 10);
fid = fopen(fullfile(D.out, 'surrogate_rules.txt'), 'w');
fprintf(fid, 'Depth-3 tree that copies the RBF SVM (held-out fidelity %.3f)\n', TB(3, 2));
treeRules(fid, T, S.names, 1, '');  treeRules(1, T, S.names, 1, '');  fclose(fid);
fig = figure('Visible', 'off', 'Position', [0 0 1300 560]);  hold on;  axis off
h = ones(1, numel(T.feat));                      % heap index of each node
for nd = 1:numel(T.feat)
    d = T.depth(nd);  x = (h(nd) - 2 ^ d + 0.5) / 2 ^ d;  yy = -d;
    if T.feat(nd) > 0
        for c = [T.left(nd), T.right(nd)]
            h(c) = 2 * h(nd) + double(c == T.right(nd));  xc = (h(c) - 2 ^ (d + 1) + 0.5) / 2 ^ (d + 1);
            plot([x xc], [yy, yy - 1], '-', 'Color', [0.6 0.6 0.6]);
        end
    end
end
for nd = 1:numel(T.feat)
    d = T.depth(nd);  x = (h(nd) - 2 ^ d + 0.5) / 2 ^ d;
    if T.feat(nd) > 0, lab = sprintf('%s <= %.3g ?', S.names{T.feat(nd)}, T.thr(nd));  clr = [1 1 1];
    elseif T.frac(nd) > 0.5, lab = sprintf('ROAD %.0f%%', 100 * T.frac(nd));  clr = [0.88 0.93 1];
    else, lab = sprintf('BUILDING %.0f%%', 100 * (1 - T.frac(nd)));  clr = [0.93 0.86 1]; end
    text(x, -d, lab, 'HorizontalAlignment', 'center', 'BackgroundColor', clr, 'EdgeColor', [0.4 0.4 0.4], 'FontSize', 9, 'Interpreter', 'none');
end
xlim([0 1]);  ylim([-3.4 0.4]);
title(sprintf('The RBF SVM as a depth-3 tree (left = yes). Agrees on %.1f%% of held-out patches', 100 * TB(3, 2)));
labSave(fig, D.out, 'l3_surrogate_tree');
end

function treeRules(fid, T, names, nd, ind)
if T.feat(nd) == 0
    c = 'building';  if T.frac(nd) > 0.5, c = 'road'; end
    fprintf(fid, '%s-> %s (road share %.2f)\n', ind, c, T.frac(nd));  return
end
fprintf(fid, '%sif %s <= %.4g\n', ind, names{T.feat(nd)}, T.thr(nd));  treeRules(fid, T, names, T.left(nd), [ind '   ']);
fprintf(fid, '%selse\n', ind);  treeRules(fid, T, names, T.right(nd), [ind '   ']);
end

% ------------------------------------------------------------- (4) ablation
function labAblation(D)
% Which kind of evidence matters? Drop one feature family, or keep only that one.
% Settings stay at the most common tuned pair, so only the features change.
S = D.S;  fam = featureFamilies(S.names);  g = modeRow(S.chR);
FAM = {'colour', 'edges', 'texture', 'shape', 'morphology'};  TB = zeros(11, 5);
F = S.FEAT;  y = S.y;  fold = S.foldOf;
parfor q = 1:11
    if q == 1, use = true(1, numel(fam)); elseif q <= 6, use = fam ~= q - 1; else, use = fam == q - 6; end
    acc = cvRbf(F(:, use), y, fold, g);  [lo, hi] = wilsonCI(myRound(acc * numel(y)), numel(y));
    TB(q, :) = [q, mySum(double(use)), acc, lo, hi];
end
lab = [{'all 34'}, strcat({'no '}, FAM), strcat({'only '}, FAM)];
for q = 1:11, fprintf('%-16s %2d features: %.3f (%.3f-%.3f)\n', lab{q}, TB(q, 2:5)); end
writeTable(fullfile(D.out, 'ablation.csv'), 'row,features,accuracy,ci_low,ci_high', TB);
fig = figure('Visible', 'off', 'Position', [0 0 1000 480]);
barh(TB(end:-1:1, 3), 'FaceColor', [0.55 0.65 0.85]);  hold on
for q = 1:11, plot(TB(12 - q, 4:5), [q q], 'k-', 'LineWidth', 1.4); end
set(gca, 'YTick', 1:11, 'YTickLabel', lab(end:-1:1));  xlim([0.5 1]);  grid on
xlabel('accuracy on held-out images (95% Wilson interval)');  title('What the SVM loses without each feature family');
labSave(fig, D.out, 'l4_ablation');
end

% ------------------------------------------------------- (5) learning curve
function labLearning(D)
% Would more images help? Train on a random share of the training IMAGES (not
% patches) of each fold and test on the same held-out fold; 8 random draws per share.
S = D.S;  g = modeRow(S.chR);  FR = [0.1 0.2 0.35 0.5 0.75 1];  nR = 8;
F = S.FEAT;  y = S.y;  fold = S.foldOf;  src = S.src;  K = D.C.K;  seed = D.C.seed;
A = zeros(numel(FR), nR, 2);  NI = zeros(numel(FR), nR);
for a = 1:numel(FR)
    parfor r = 1:nR
        ok = zeros(1, 2);  ni = 0;
        for k = 1:K
            te = fold == k;  imgs = uniqueInts(src(~te));  imgs = imgs(:)';
            m = myMax(myRound(FR(a) * numel(imgs)), 2);  sd = seed + 1000 * a + 100 * r + k;  tr = false(size(te));
            for tries = 1:200                       % both classes are needed
                po = lcgShuffle(numel(imgs), sd + 7919 * tries);  tr = false(size(te));
                for i = imgs(po(1:m)), tr = tr | src == i; end
                if mySum(double(y(tr) == 1)) >= 10 && mySum(double(y(tr) == 0)) >= 10, break; end
            end
            [Ztr, Zte] = standardiseTrainTest(F(tr, :), F(te, :));
            ok(1) = ok(1) + mySum(double((rbfP(Ztr, y(tr), Zte, g) > 0) == (y(te) == 1)));
            ok(2) = ok(2) + mySum(double((predictLogReg(trainLogReg(Ztr, y(tr), 0.05), Zte) > 0.5) == (y(te) == 1)));
            ni = ni + m / K;
        end
        A(a, r, :) = ok / numel(y);  NI(a, r) = ni;
    end
end
x = meanOf2(NI')';  TB = [x, meanOf2(A(:, :, 1)')', sdOf2(A(:, :, 1)')', meanOf2(A(:, :, 2)')', sdOf2(A(:, :, 2)')'];
fprintf('%4.1f training images: RBF SVM %.3f (sd %.3f), logistic regression %.3f (sd %.3f)\n', TB');
writeTable(fullfile(D.out, 'learning_curve.csv'), 'training_images,acc_rbf,sd_rbf,acc_lr,sd_lr', TB);
fig = figure('Visible', 'off', 'Position', [0 0 720 480]);  hold on
errorbar(TB(:, 1), TB(:, 2), TB(:, 3), 'o-', 'LineWidth', 1.7);  errorbar(TB(:, 1), TB(:, 4), TB(:, 5), 's--', 'LineWidth', 1.7);
legend({'RBF SVM', 'logistic regression'}, 'Location', 'southeast');  grid on
xlabel('training images per fold');  ylabel('accuracy on held-out images (mean, sd of 8 draws)');
title('Would more images help?');
labSave(fig, D.out, 'l5_learning_curve');
end

% -------------------------------------------------------------- (6) leakage
function labLeakage(D)
% (a) The mistake this project avoids: random patch folds put patches of one image in
%     both training and test. Same model, same settings, ten shuffles of each kind.
% (b) Permutation test: shuffle the labels, repeat the grouped CV 199 times. If the
%     pipeline leaked the answer, shuffled labels would still score above chance.
S = D.S;  g = modeRow(S.chR);  F = S.FEAT;  y = S.y;  src = S.src;  fold = S.foldOf;  K = D.C.K;
n = numel(y);  seed = D.C.seed;  nS = 10;  G = zeros(nS, 2);
parfor q = 1:nS
    po = lcgShuffle(n, seed + 500 + q);  fr = zeros(n, 1);  fr(po) = myMod((1:n)' - 1, K) + 1;
    G(q, :) = [cvRbf(F, y, fr, g), cvRbf(F, y, imageFolds(src, K, seed + 600 + q), g)];
end
fprintf('random patch folds %.3f (sd %.3f); whole-image folds %.3f (sd %.3f); optimism %.3f\n', ...
        meanOf(G(:, 1)), sdOf2(G(:, 1)), meanOf(G(:, 2)), sdOf2(G(:, 2)), meanOf(G(:, 1)) - meanOf(G(:, 2)));
a0 = cvRbf(F, y, fold, g);  nP = 199;  NU = zeros(nP, 1);
parfor q = 1:nP
    NU(q) = cvRbf(F, y(lcgShuffle(n, seed + 5000 + 13 * q)), fold, g);
end
p = (1 + mySum(double(NU >= a0))) / (nP + 1);
fprintf('permutation test: real labels %.3f, shuffled labels mean %.3f, highest %.3f, p = %.3f\n', a0, meanOf(NU), maxOf(NU'), p);
writeTable(fullfile(D.out, 'leakage.csv'), 'random_patch_folds,whole_image_folds', G);
writeTable(fullfile(D.out, 'permutation_test.csv'), 'accuracy_real,mean_shuffled,max_shuffled,p_value', [a0, meanOf(NU), maxOf(NU'), p]);
fig = figure('Visible', 'off', 'Position', [0 0 1100 430]);
subplot(1, 2, 1);  hold on
plot(1 + (1:nS) / 50 - 0.1, G(:, 1), 'o', 2 + (1:nS) / 50 - 0.1, G(:, 2), 's', 'MarkerSize', 8, 'LineWidth', 1.4);
plot([0.8 1.2], meanOf(G(:, 1)) * [1 1], 'k-', [1.8 2.2], meanOf(G(:, 2)) * [1 1], 'k-', 'LineWidth', 2);
set(gca, 'XTick', 1:2, 'XTickLabel', {'random patches (leaks)', 'whole images (honest)'});  xlim([0.5 2.5]);  grid on
ylabel('cross-validated accuracy');  title('How much a leaky split flatters the model');
subplot(1, 2, 2);  hold on;  e = 0.40:0.01:0.60;  c = zeros(1, numel(e) - 1);
for j = 1:numel(c), c(j) = mySum(double(NU >= e(j) & NU < e(j + 1))); end
bar(e(1:end - 1) + 0.005, c, 1, 'FaceColor', [0.7 0.7 0.7]);  plot([a0 a0], [0 myMax(c)], 'r-', 'LineWidth', 2.5);
xlim([0.35 1]);  legend({'shuffled labels', 'real labels'}, 'Location', 'north');  grid on
xlabel('accuracy');  ylabel('number of shuffles');  title(sprintf('Permutation test, p = %.3f', p));
labSave(fig, D.out, 'l6_leakage');
end

% ---------------------------------------------------------------- (7) t-SNE
function labTsne(D)
% The 34-D feature space drawn in 2-D with hand-coded t-SNE, then with the real patches.
S = D.S;  Z = zscore(S.FEAT);  n = size(Z, 1);
[Y, kl, pe] = tsne2(Z, 30, 750);
fprintf('t-SNE: KL divergence %.3f, perplexity reached %.3f-%.3f (asked 30)\n', kl, pe);
nn = zeros(1, 2);  W = {Z, Y};
for h = 1:2
    q = mySum(W{h} .^ 2, 2);  D2 = q + q' - 2 * (W{h} * W{h}');  D2(1:n + 1:end) = inf;
    for i = 1:n, [~, o] = mySortIdx(D2(i, :));  nn(h) = nn(h) + meanOf(double(S.y(o(1:10)) == S.y(i))) / n; end
end
fprintf('share of the 10 nearest neighbours with the same class: %.3f in 34-D, %.3f in the map\n', nn);
writeTable(fullfile(D.out, 'tsne.csv'), 'x,y,road,source_image,rbf_score', [Y, S.y, S.src, S.SC(:, 5)]);
bad = (S.SC(:, 5) > 0) ~= (S.y == 1);  cr = D.C.COL6(D.C.ROAD, :) / 255;  cb = D.C.COL6(D.C.BUILDING, :) / 255;
fig = figure('Visible', 'off', 'Position', [0 0 900 800]);  hold on;  axis off
scatter(Y(S.y == 1, 1), Y(S.y == 1, 2), 26, cr, 'filled');  scatter(Y(S.y == 0, 1), Y(S.y == 0, 2), 26, cb, 'filled');
plot(Y(bad, 1), Y(bad, 2), 'ro', 'MarkerSize', 11, 'LineWidth', 1.6);
legend({'road', 'building', 'RBF SVM wrong'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
title('800 patches, 34 features, hand-coded t-SNE');
labSave(fig, D.out, 'l7_tsne');
nG = 44;  cs = 44;  A = 255 * ones(nG * cs, nG * cs, 3, 'uint8');  used = false(nG);   % one patch per grid cell
lo = myMin(Y);  hi = myMax(Y);  B = myFloor((Y - lo) ./ (hi - lo) * (nG - 1e-6)) + 1;  pix = myFloor((0:cs - 7) * 64 / (cs - 6)) + 1;
for i = 1:n
    r = nG + 1 - B(i, 2);  c = B(i, 1);
    if used(r, c), continue; end
    used(r, c) = true;  R0 = (r - 1) * cs;  C0 = (c - 1) * cs;  clr = cr;  if S.y(i) == 0, clr = cb; end
    for h = 1:3
        A(R0 + (2:cs - 1), C0 + (2:cs - 1), h) = uint8(255 * clr(h));
        A(R0 + (4:cs - 3), C0 + (4:cs - 3), h) = D.X(pix, pix, h, i);
    end
end
imwrite(A, fullfile(D.out, 'l7_tsne_patches.png'));
end

function [Y, kl, pe] = tsne2(Z, perp, nIt)
% t-SNE (van der Maaten and Hinton 2008).
%   p_j|i = exp(-b_i |z_i - z_j|^2) / sum, b_i found by bisection so that
%   2^H(P_i) = perp;   p_ij = (p_j|i + p_i|j) / 2n
%   q_ij = (1 + |y_i - y_j|^2)^-1 / sum   (Student t, heavy tails)
%   minimise KL(P|Q);  dKL/dy_i = 4 sum_j (p_ij - q_ij)(y_i - y_j)(1 + |y_i - y_j|^2)^-1
% Start = first two principal components, scaled small, so the map is repeatable.
n = size(Z, 1);  q = mySum(Z .^ 2, 2);  D2 = myMax(q + q' - 2 * (Z * Z'), 0);
P = zeros(n);  H = zeros(n, 1);  goal = myLog(perp);
for i = 1:n
    d = D2(i, [1:i - 1, i + 1:n]);  d = d - myMin(d);  lo = 0;  hi = inf;  b = 1;
    for it = 1:60
        p = myExp(-b * d);  sP = mySum(p);  H(i) = myLog(sP) + b * mySum(d .* p) / sP;
        if myAbs(H(i) - goal) < 1e-6, break; end
        if H(i) > goal, lo = b;  if hi == inf, b = 2 * b; else, b = (lo + hi) / 2; end
        else, hi = b;  b = (lo + hi) / 2; end
    end
    P(i, [1:i - 1, i + 1:n]) = p / sP;
end
pe = myExp([myMin(H), myMax(H)]);
P = myMax((P + P') / (2 * n), 1e-12);
[V, lam] = jacobiEig(Z' * Z / (n - 1));  o = descendingOrder(lam);
Y = Z * V(:, o(1:2));  Y = Y / mySqrt(lam(o(1))) * 1e-2;
U = zeros(n, 2);  G = ones(n, 2);
for it = 1:nIt
    ex = 1;  mo = 0.8;  if it <= 120, ex = 12;  mo = 0.5; end
    q = mySum(Y .^ 2, 2);  N = 1 ./ (1 + myMax(q + q' - 2 * (Y * Y'), 0));  N(1:n + 1:end) = 0;
    sN = mySum(N(:));  M = (ex * P - N / sN) .* N;
    g = 4 * (mySum(M, 2) .* Y - M * Y);
    same = (g > 0) == (U > 0);  G(same) = G(same) * 0.8;  G(~same) = G(~same) + 0.2;  G = myMax(G, 0.01);
    U = mo * U - 100 * G .* g;  Y = Y + U;  Y = Y - meanOf2(Y);
end
Q = myMax(N / sN, 1e-12);  K = P .* (myLog(P) - myLog(Q));  K(1:n + 1:end) = 0;  kl = mySum(K(:));
end

% ----------------------------------------------------------- (8) robustness
function labRobustness(D)
% Held-out patches are damaged (training stays clean): sensor noise, blur, light, and
% quarter turns. A map has no "up", so a good feature set should ignore a rotation.
S = D.S;  K = D.C.K;  n = numel(S.y);  X = D.X;  P = D.C.P;
[CD, KIND] = conditions();  nC = numel(KIND);  RF = cell(1, nC);
NB = noiseTiles(P, D.C.seed);
fprintf('noise tiles: mean %.4f, sd %.4f\n', meanOf(NB(:)), mySqrt(meanOf((NB(:) - meanOf(NB(:))) .^ 2)));
ZM = cell(K, 2);  MD = cell(1, K);  ML = cell(1, K);
for k = 1:K
    tr = S.foldOf ~= k;  [Ztr, ~, mu, sd] = standardiseKeep(S.FEAT(tr, :));
    ZM(k, :) = {mu, sd};  MD{k} = rbfFit(Ztr, S.y(tr), S.chR(k, :));  ML{k} = trainLogReg(Ztr, S.y(tr), 0.05);
end
TB = zeros(nC, 6);  base = [];
for c = 1:nC
    Fc = zeros(n, size(S.FEAT, 2));  kd = KIND(c);  lv = CD{c, 2};
    parfor j = 1:n
        Fc(j, :) = extractFeatures(corruptPatch(X(:, :, :, j), kd, lv, NB(:, :, :, myMod(j, 8) + 1))); %#ok<PFBNS>
    end
    RF{c} = Fc;  s = zeros(n, 1);  sL = s;
    for k = 1:K
        te = S.foldOf == k;  Zc = (Fc(te, :) - ZM{k, 1}) ./ ZM{k, 2};
        s(te) = rbfPredict(MD{k}, Zc);  sL(te) = predictLogReg(ML{k}, Zc) - 0.5;
    end
    call = s > 0;  if c == 1, base = call; end
    TB(c, :) = [c, meanOf(double(call == (S.y == 1))), meanOf(double(call(S.y == 1))), meanOf(double(~call(S.y == 0))), ...
                meanOf(double(call == base)), meanOf(double((sL > 0) == (S.y == 1)))];
    fprintf('%-12s RBF %.3f (road %.3f, building %.3f), same answer as clean %.3f, LR %.3f\n', CD{c, 1}, TB(c, 2:6));
end
fprintf('CHECK clean row equals the final tuned RBF: |diff| %.2g\n', myAbs(TB(1, 2) - S.R(5, 1)));
save(fullfile(D.out, 'robust_features.mat'), 'RF');
writeTable(fullfile(D.out, 'robustness.csv'), 'condition,acc_rbf,road_recall,building_recall,agreement_with_clean,acc_lr', TB);
fig = figure('Visible', 'off', 'Position', [0 0 1300 640]);  j = myFind(S.y == 1, 1);
for c = 1:nC
    subplot(3, nC, c);  image(uint8(corruptPatch(X(:, :, :, j), KIND(c), CD{c, 2}, NB(:, :, :, 2))));  axis image off
    title(CD{c, 1}, 'FontSize', 7);
end
subplot(3, 1, [2 3]);  bar(TB(:, [2 6]));  ylim([0.4 1]);  grid on
set(gca, 'XTick', 1:nC, 'XTickLabel', CD(:, 1), 'XTickLabelRotation', 30);
legend({'RBF SVM', 'logistic regression'}, 'Location', 'southwest');  ylabel('accuracy on held-out images');
labSave(fig, D.out, 'l8_robustness');
end

function [CD, KIND] = conditions()
% Test conditions; KIND: 0 none, 1 noise, 2 blur, 3 light, 4 quarter turns.
CD = {'clean', 0; 'noise sd 5', 5; 'noise sd 15', 15; 'noise sd 30', 30; 'blur x1', 1; 'blur x3', 3; 'blur x6', 6; ...
      'light 60%', 0.6; 'light 80%', 0.8; 'light 120%', 1.2; 'turn 90', 1; 'turn 180', 2; 'turn 270', 3};
KIND = [0 1 1 1 2 2 2 3 3 3 4 4 4];
end

function NB = noiseTiles(P, seed)
% Eight tiles of N(0, 1) noise by Box-Muller: sqrt(-2 log u1) cos(2 pi u2).
NB = zeros(P, P, 3, 8);  r = seed;  m = P * P * 3;
for b = 1:8
    [u, r] = parkMiller(2 * m, r);  [~, co] = mySinCos(2 * PI() * u(m + 1:end));
    NB(:, :, :, b) = reshape(mySqrt(-2 * myLog(myMax(u(1:m), 1e-12))) .* co, P, P, 3);
end
end

% ------------------------------------------------- (9) repair by augmentation
function labAugment(D)
% The robustness test shows the weak spot (dim light, blur). Repair: add darker,
% brighter and blurred copies of the TRAINING patches. The copies use levels that are
% never tested (light 70 % and 130 %, blur x2), and test images stay unseen.
file = fullfile(D.out, 'robust_features.mat');
if ~exist(file, 'file'), labRobustness(D); end
Q = load(file);  RF = Q.RF;  S = D.S;  n = numel(S.y);  K = D.C.K;  X = D.X;
AK = [3 3 2];  AL = [0.7 1.3 2];  FA = cell(1, 3);
for a = 1:3
    Fc = zeros(n, size(S.FEAT, 2));  kd = AK(a);  lv = AL(a);
    parfor j = 1:n, Fc(j, :) = extractFeatures(corruptPatch(X(:, :, :, j), kd, lv, 0)); end
    FA{a} = Fc;
end
[CD, KIND] = conditions();  nC = numel(KIND);  H = zeros(K, nC, 2);
F = S.FEAT;  y = S.y;  fold = S.foldOf;  chR = S.chR;
parfor k = 1:K
    tr = fold ~= k;  te = ~tr;  h = zeros(nC, 2); %#ok<PFBNS>
    for v = 1:2                                   % 1 = clean training, 2 = augmented
        Ft = F(tr, :);  yt = y(tr);
        if v == 2, Ft = [Ft; FA{1}(tr, :); FA{2}(tr, :); FA{3}(tr, :)];  yt = [yt; yt; yt; yt]; end %#ok<PFBNS>
        [Z, ~, mu, sd] = standardiseKeep(Ft);  M = rbfFit(Z, yt, chR(k, :));
        for c = 1:nC
            h(c, v) = mySum(double((rbfPredict(M, (RF{c}(te, :) - mu) ./ sd) > 0) == (y(te) == 1)));
        end
    end
    H(k, :, :) = h;
end
TB = [(1:nC)', reshape(mySum(H, 1), nC, 2) / n];
for c = 1:nC, fprintf('%-12s clean training %.3f, augmented %.3f (%+.3f)\n', CD{c, 1}, TB(c, 2:3), TB(c, 3) - TB(c, 2)); end
fprintf('mean over the 12 damaged conditions: %.3f -> %.3f\n', meanOf(TB(2:end, 2)), meanOf(TB(2:end, 3)));
writeTable(fullfile(D.out, 'augment.csv'), 'condition,acc_clean_training,acc_augmented_training', TB);
fig = figure('Visible', 'off', 'Position', [0 0 1100 450]);  bar(TB(:, 2:3));  ylim([0.4 1]);  grid on
set(gca, 'XTick', 1:nC, 'XTickLabel', CD(:, 1), 'XTickLabelRotation', 30);  ylabel('accuracy on held-out images');
legend({'trained on clean patches', 'trained with light and blur copies'}, 'Location', 'southwest');
title('Repairing the weak spot: RBF SVM before and after augmentation');
labSave(fig, D.out, 'l9_augment');
end

function O = corruptPatch(rgb, kind, lv, NT)
I = double(rgb);
switch kind
    case 1, I = I + lv * NT;
    case 2
        for b = 1:3
            for q = 1:lv, I(:, :, b) = conv2same(I(:, :, b), [1 2 1; 2 4 2; 1 2 1] / 16); end
        end
    case 3, I = I * lv;
    case 4
        for q = 1:lv, I = permute(I(:, end:-1:1, :), [2 1 3]); end
end
O = uint8(myMin(myMax(I, 0), 255));
end

% ----------------------------------------------------------- (10) graph cut
function labGraphCut(D)
% Roads are connected, so neighbouring windows should agree. Binary Markov random
% field on the window grid, solved EXACTLY by max-flow / min-cut (Greig et al. 1989):
%   E(w) = sum_i -log p_i(w_i) + lambda * (number of 4-neighbours that differ)
% p(road) = (1 - p_other) * p_road|road-or-building, both Platt-scaled on other folds.
% lambda is chosen for each image on the OTHER nine images, so no image tunes itself.
S = D.S;  C = D.C;  nM = numel(D.maps);  LG = [0 0.25 0.5 1 1.5 2 3];
checkMinCut(C.seed);
A = zeros(nM, numel(LG), 4);  B = zeros(nM, 4);  W = cell(nM, numel(LG));  gap = zeros(nM, numel(LG));
for r = 1:nM
    m = D.maps{r};  [p, w3] = mapProb(D, m);
    q = mapMetrics(paintWindows(w3, m.rr, m.cc, size(m.Lr), C.P), m.Lr, C.ROAD, C.BUILDING);  B(r, :) = q(1:4);
    nc = size(m.Lr, 2) / C.P;  nr = size(m.Lr, 1) / C.P;
    parfor a = 1:numel(LG)
        [w, f, e] = minCut(reshape(p, nc, nr), LG(a));  gap(r, a) = myAbs(f - e);
        v = mapMetrics(paintWindows(w, m.rr, m.cc, size(m.Lr), C.P), m.Lr, C.ROAD, C.BUILDING); %#ok<PFBNS>
        A(r, a, :) = v(1:4);  W{r, a} = w;
    end
end
fprintf('CHECK max-flow equals the energy of the cut on every map: max |diff| %.2g\n', myMax(gap(:)));
TB = zeros(nM, 14);  pick = zeros(1, nM);
for r = 1:nM
    o = [1:r - 1, r + 1:nM];  [~, a] = maxOf(meanOf2(A(o, :, 2)));  pick(r) = a;
    TB(r, :) = [D.maps{r}.img, LG(a), B(r, :), reshape(A(r, 1, :), 1, 4), reshape(A(r, a, :), 1, 4)];
end
writeTable(fullfile(D.out, 'graphcut.csv'), ['image,lambda,rule_iou_rb,rule_iou,rule_prec,rule_rec,' ...
    'prob_iou_rb,prob_iou,prob_prec,prob_rec,cut_iou_rb,cut_iou,cut_prec,cut_rec'], TB);
v = meanOf2(TB(:, 3:14));  lab = {'two-stage rule', 'p(road) > 0.5', 'graph cut'};
fprintf('%-16s IoU r+b   IoU all   precision   recall  (mean of %d images)\n', '', nM);
for h = 1:3, fprintf('%-16s %.3f     %.3f     %.3f       %.3f\n', lab{h}, v(4 * h - 3:4 * h)); end
fprintf('images where the cut beats p > 0.5 on IoU: %d, worse: %d; lambda used: %s\n', mySum(double(TB(:, 12) > TB(:, 8) + 1e-9)), ...
        mySum(double(TB(:, 12) < TB(:, 8) - 1e-9)), sprintf('%.2g ', TB(:, 2)));
fprintf('lambda %.2f: mean IoU all %.3f\n', [LG; meanOf2(A(:, :, 2))]);
show = [1 6 10];  b1 = 4;  fig = figure('Visible', 'off', 'Position', [0 0 1300 950]);  cr = D.C.COL6(C.ROAD, :) / 255;
for h = 1:3
    r = show(h);  m = D.maps{r};  T = double(m.Lr) == C.ROAD;
    subplot(3, 4, 4 * h - 3);  image(m.I);  axis image off;  title(sprintf('image %d', m.img));
    subplot(3, 4, 4 * h - 2);  image(tintMask(m.I, T, cr));  axis image off;  title('true road');
    subplot(3, 4, 4 * h - 1);  image(tintMask(m.I, paintWindows(W{r, 1}, m.rr, m.cc, size(m.Lr), C.P), cr));  axis image off;
    title(sprintf('window by window, IoU %.2f', TB(r, 8)));
    subplot(3, 4, 4 * h);  image(tintMask(m.I, paintWindows(W{r, b1}, m.rr, m.cc, size(m.Lr), C.P), cr));  axis image off;
    title(sprintf('graph cut, lambda %g, IoU %.2f', LG(b1), A(r, b1, 2)));
end
labSave(fig, D.out, 'l10_graphcut');
end

function [p, w3, pO, pR] = mapProb(D, m)
% Calibrated p(road) per window of a held-out map, and the two-stage yes/no rule.
S = D.S;  k = m.k;  tr = S.foldOf ~= k;  tr3 = D.fold3 ~= k;
[Z2, ~, mu2, sd2] = standardiseKeep(S.FEAT(tr, :));  M2 = rbfFit(Z2, S.y(tr), S.chR(k, :));
[Z1, ~, mu1, sd1] = standardiseKeep(D.F3(tr3, :));  M1 = rbfFit(Z1, D.isO(tr3), D.ch1(k, :));
s1 = rbfPredict(M1, (m.Fw - mu1) ./ sd1);  s2 = rbfPredict(M2, (m.Fw - mu2) ./ sd2);
a1 = plattFit(D.s1(tr3), D.isO(tr3));  a2 = plattFit(S.SC(tr, 5), S.y(tr));
pO = sigmoid(a1(1) * s1 + a1(2));  pR = sigmoid(a2(1) * s2 + a2(2));
p = myMin(myMax((1 - pO) .* pR, 1e-3), 1 - 1e-3);  w3 = s1 <= 0 & s2 > 0;
end

function [w, flow, en] = minCut(p, lam)
% Source side = road. Arc s->i costs -log(1 - p_i) (paid when i is NOT road), arc
% i->t costs -log p_i (paid when i IS road), neighbours are joined by lam both ways.
% Edmonds-Karp: breadth-first search for the shortest path with capacity left, push
% the bottleneck, repeat. When none is left, what s still reaches is the road set.
[h, g] = size(p);  n = h * g;  s = n + 1;  t = n + 2;  R = zeros(n + 2);  id = reshape(1:n, h, g);  TOL = 1e-12;
c1 = -myLog(p(:));  c0 = -myLog(1 - p(:));
E = [reshape(id(1:end - 1, :), [], 1), reshape(id(2:end, :), [], 1); reshape(id(:, 1:end - 1), [], 1), reshape(id(:, 2:end), [], 1)];
for e = 1:size(E, 1), R(E(e, 1), E(e, 2)) = lam;  R(E(e, 2), E(e, 1)) = lam; end
d = myMin(c0, c1);  flow = mySum(d);             % the two-arc paths s->i->t at once
R(s, 1:n) = (c0 - d)';  R(1:n, t) = c1 - d;
while true
    lev = zeros(1, n + 2);  lev(s) = 1;  fr = s;  L = 1;
    while ~isempty(fr) && lev(t) == 0
        nx = mySum(double(R(fr, :) > TOL), 1) > 0 & lev == 0;  L = L + 1;  lev(nx) = L;  fr = myFind(nx);
    end
    if lev(t) == 0, break; end
    path = t;                                    % walk back through the levels
    while path(1) ~= s, path = [myFind(lev' == lev(path(1)) - 1 & R(:, path(1)) > TOL, 1), path]; end %#ok<AGROW>
    b = inf;  for j = 1:numel(path) - 1, b = myMin(b, R(path(j), path(j + 1))); end
    for j = 1:numel(path) - 1
        R(path(j), path(j + 1)) = R(path(j), path(j + 1)) - b;  R(path(j + 1), path(j)) = R(path(j + 1), path(j)) + b;
    end
    flow = flow + b;
end
w = lev(1:n)' > 0;  en = cutEnergy(w, c0, c1, E, lam);
end

function en = cutEnergy(w, c0, c1, E, lam)
en = mySum(c1 .* w) + mySum(c0 .* ~w) + lam * mySum(double(w(E(:, 1)) ~= w(E(:, 2))));
end

function checkMinCut(seed)
% Twenty random 3 x 3 problems against all 512 labelings.
worst = 0;  r = seed;  E = [1 2; 2 3; 4 5; 5 6; 7 8; 8 9; 1 4; 2 5; 3 6; 4 7; 5 8; 6 9];
for q = 1:20
    [u, r] = parkMiller(10, r);  p = 0.02 + 0.96 * u(1:9);  lam = 2 * u(10);  best = inf;
    for v = 0:511
        w = myMod(myFloor(v ./ 2 .^ (0:8)'), 2) == 1;  best = myMin(best, cutEnergy(w, -myLog(1 - p), -myLog(p), E, lam));
    end
    [~, ~, en] = minCut(reshape(p, 3, 3), lam);  worst = myMax(worst, myAbs(en - best));
end
fprintf('CHECK min-cut finds the true optimum of 20 small problems (all 512 labelings tried): max |diff| %.2g\n', worst);
end

function O = tintMask(I, M, clr)
O = double(I) / 255;
for b = 1:3, L = O(:, :, b);  L(M) = 0.45 * L(M) + 0.55 * clr(b);  O(:, :, b) = L; end
end

% ------------------------------------------------------- (11) scan animation
function labScan(D)
% The whole method as a moving picture: the window slides, each patch gets its class.
m = D.maps{1};  P = D.C.P;  [p, w3, pO] = mapProb(D, m);
CL = [D.C.COL6(D.C.ROAD, :); D.C.COL6(D.C.BUILDING, :); 120 120 120] / 255;
cls = 2 * ones(numel(p), 1);  cls(pO > 0.5) = 3;  cls(w3) = 1;
L = double(m.I) / 255;  Rt = 0.12 * ones(size(L));  file = fullfile(D.out, 'l11_scan.gif');
for j = 1:numel(p)
    r = m.rr(j):m.rr(j) + P - 1;  c = m.cc(j):m.cc(j) + P - 1;
    F = L;  F(r([1:4, end - 3:end]), c, 1:2) = 1;  F(r, c([1:4, end - 3:end]), 1:2) = 1;
    F(r([1:4, end - 3:end]), c, 3) = 0;  F(r, c([1:4, end - 3:end]), 3) = 0;      % yellow frame
    for b = 1:3
        L(r, c, b) = 0.55 * L(r, c, b) + 0.45 * CL(cls(j), b);
        Rt(r, c, b) = p(j) * CL(1, b) + (1 - p(j)) * 0.12;     % brightness = p(road)
    end
    fr = [F, ones(size(F, 1), 12, 3), Rt];  fr = uint8(255 * fr(1:2:end, 1:2:end, :));
    [ix, map] = cubePalette(fr);
    if j == 1, imwrite(ix, map, file, 'gif', 'LoopCount', inf, 'DelayTime', 0.06);
    else, dt = 0.06;  if j == numel(p), dt = 3; end
        imwrite(ix, map, file, 'gif', 'WriteMode', 'append', 'DelayTime', dt); end
end
fprintf('scan of image %d: %d windows, %d road, %d building, %d other\n', m.img, numel(p), ...
        mySum(double(cls == 1)), mySum(double(cls == 2)), mySum(double(cls == 3)));
end

function [ix, map] = cubePalette(fr)
% Hand-written colour quantiser for the GIF: a fixed 6 x 6 x 6 colour cube (216 colours).
q = myFloor(double(fr) / 255 * 5 + 0.5);                  % 0..5 in each channel
ix = uint8(q(:, :, 1) * 36 + q(:, :, 2) * 6 + q(:, :, 3));
k = (0:215)';  map = [myFloor(k / 36), myMod(myFloor(k / 6), 6), myMod(k, 6)] / 5;
end

% --------------------------------------------------------- SHAP map, redrawn
function labShap(D)
% The x2 map of 'extra' on a white page, with the mean |SHAP| per feature of each
% family (the sum favours families with many features).
m = D.maps{1};  S = D.S;  tr = S.foldOf ~= m.k;
[Z, ~, mu, sd] = standardiseKeep(S.FEAT(tr, :));  M = rbfFit(Z, S.y(tr), S.chR(m.k, :));
Zw = (m.Fw - mu) ./ sd;  w = rbfPredict(M, Zw) > 0;  road = myFind(w);  nF = size(Z, 2);
PH = zeros(numel(road), nF);  seed = D.C.seed;
parfor j = 1:numel(road), PH(j, :) = shapRBF(M, Zw(road(j), :), zeros(1, nF), 50, seed + 100 * j); end %#ok<PFBNS>
fam = featureFamilies(S.names);  first = struct('I', m.I, 'rr', m.rr, 'cc', m.cc, 'w', w);
for g = 1:5, PH(:, fam == g) = PH(:, fam == g) / mySum(double(fam == g)); end
shapMap(first, PH, fam, D.C.P, D.out);
sh = zeros(numel(road), 5);
for g = 1:5, sh(:, g) = mySum(myAbs(PH(:, fam == g)), 2); end
win = zeros(1, 5);  for j = 1:numel(road), [~, g] = maxOf(sh(j, :));  win(g) = win(g) + 1; end
fprintf('windows led by colour %d, edges %d, texture %d, shape %d, morphology %d\n', win);
end

%% =====================================================================
%%   Helpers reused unchanged from ADS_midterm.m
%% =====================================================================
%%                        TASK 2 helper functions
%% =====================================================================

function tf = ismemberRow(v, list)
% tf(k) is true when v(k) appears in list (hand-written ismember)
tf = false(1, numel(v));
for k = 1:numel(list)
    tf = tf | (v == list(k));
end
end
function [L, exact] = labelMask(M, COL)
% Label each pixel with the class whose colour is nearest in RGB space:
%   L(x,y) = argmin_c (R-Rc)^2 + (G-Gc)^2 + (B-Bc)^2
% Rows are processed in blocks of 512 to keep memory small for 6000x6000 masks.
[H, W, ~] = size(M);
L = zeros(H, W, 'uint8');
nExact = 0;
for r0 = 1:512:H
    r1  = myMin(r0 + 511, H);
    blk = double(M(r0:r1, :, :));
    best = inf(r1 - r0 + 1, W);
    lab  = zeros(r1 - r0 + 1, W);
    for k = 1:size(COL, 1)
        d = (blk(:, :, 1) - COL(k, 1)).^2 + (blk(:, :, 2) - COL(k, 2)).^2 + ...
            (blk(:, :, 3) - COL(k, 3)).^2;
        better = d < best;               % pixels closer to class k than before
        best(better) = d(better);
        lab(better)  = k;
    end
    nExact = nExact + mySum(best(:) == 0);
    L(r0:r1, :) = uint8(lab);
end
exact = nExact / (H * W);
end

function F = patchFractions(L, P, nC)
% Fraction of pixels of each class inside every non-overlapping PxP patch.
% The image is cropped to a multiple of P, then reshaped so each patch becomes
% one slice; summing a slice counts its pixels (no loop over pixels needed).
nr = myFloor(size(L, 1) / P);  nc = myFloor(size(L, 2) / P);
L  = L(1:nr * P, 1:nc * P);
F  = zeros(nr, nc, nC);
for c = 1:nC
    R = reshape(double(L == c), P, nr, P, nc);
    F(:, :, c) = reshape(mySum(mySum(R, 1), 3), nr, nc) / (P * P);
end
end

function p = lcgShuffle(n, seed)
% Fisher-Yates shuffle driven by a linear congruential generator
%   s_{k+1} = (a s_k + c) mod m,  a = 1103515245, c = 12345, m = 2^31
p = 1:n;  s = seed;
for i = n:-1:2
    s = myMod(1103515245 * s + 12345, 2^31);
    j = myFloor(s / 2^31 * i) + 1;              % uniform index in 1..i
    t = p(i);  p(i) = p(j);  p(j) = t;
end
end

%% =====================================================================
%%                     TASK 3: feature engineering
%% =====================================================================
function [f, names] = extractFeatures(rgb)
% 34 features in nine families. All maths is written out in the report.
LAP_ZC_STEP = 0.02;     % a sign change counts as a Laplacian zero crossing only if the jump exceeds this
I = double(rgb) / 255;                                  % RGB in [0,1]
Y = 0.299 * I(:, :, 1) + 0.587 * I(:, :, 2) + 0.114 * I(:, :, 3);   % luminance (ITU-R BT.601)
Ys = preprocess(Y);                                     % Week 3: median, then Gaussian

% (1) colour statistics -------------------------------------------- 6
cs = zeros(1, 6);
for b = 1:3
    v = I(:, :, b);  v = v(:);
    cs(b)     = meanOf(v);
    cs(b + 3) = mySqrt(meanOf((v - cs(b)).^2));
end
% (2) luminance moments -------------------------------------------- 4
m = moments(Ys(:));                                     % mean, std, skewness, kurtosis
% (3) edges (Sobel) ------------------------------------------------- 4
Gx  = conv2same(Ys, [-1 0 1; -2 0 2; -1 0 1]);
Gy  = conv2same(Ys, [-1 -2 -1; 0 0 0; 1 2 1]);
mag = mySqrt(Gx.^2 + Gy.^2);
th  = myAtan2(Gy, Gx);                                    % gradient direction
oh  = orientationHistogram(mag, th);                    % 4 bins, magnitude-weighted
ed  = [meanOf(mag(:)), meanOf(double(mag(:) > 0.25)), maxOf(oh), entropyOf(oh) / myLog(4)];
% (4) Otsu threshold + morphology + shape -------------------------- 4
t   = otsuThreshold(Ys);
B   = Ys > t;
sh1 = shapeOf(openBinary(B));                           % bright phase
sh2 = shapeOf(openBinary(~B));                          % dark phase
if sh1(2) >= sh2(2), sh = sh1; else, sh = sh2; end      % keep the more elongated phase
mo  = [t, sh];                                          % threshold, area, elongation, compactness
% (5) texture (GLCM) ------------------------------------------------ 5
gl  = glcmFeatures(Ys, 8);
% (6) frequency (2-D DFT) ------------------------------------------- 2
fr  = fourierFeatures(Ys);
% (7) taught thresholding and grey-scale morphology (Weeks 2 and 5) - 4
[t1, t2] = otsu2Thresholds(Ys);                         % multi-level Otsu, 3 classes
op  = greyDilate3(greyDilate3(greyErode3(greyErode3(Ys))));   % opening, 5x5 square
cl  = greyErode3(greyErode3(greyDilate3(greyDilate3(Ys))));   % closing, 5x5 square
tm  = [kapurThreshold(Ys), meanOf(double(Ys(:) > t1 & Ys(:) <= t2)), ...
       meanOf(Ys(:) - op(:)), meanOf(cl(:) - Ys(:))];   % white / black top-hat means

% (8) Laplacian (second derivative) ----------------------------------- 2
%   L = d2Y/dx2 + d2Y/dy2 with the 4-neighbour kernel [0 1 0; 1 -4 1; 0 1 0]
Lp  = conv2same(Ys, [0 1 0; 1 -4 1; 0 1 0]);
zc  = (Lp(:, 1:end - 1) .* Lp(:, 2:end) < 0) & (myAbs(Lp(:, 1:end - 1) - Lp(:, 2:end)) > LAP_ZC_STEP);
zr  = (Lp(1:end - 1, :) .* Lp(2:end, :) < 0) & (myAbs(Lp(1:end - 1, :) - Lp(2:end, :)) > LAP_ZC_STEP);
la  = [meanOf(myAbs(Lp(:))), (mySum(zc(:)) + mySum(zr(:))) / (numel(zc) + numel(zr))];
% (9) histogram of oriented gradients (HOG), 2x2 cells x 9 bins ------- 3
H   = hogCells(mag, th, 2, 9);                          % 4 x 9, block-normalised (L2-Hys)
hp  = mySum(H, 1) / (mySum(H(:)) + EPS());                    % pooled histogram
cellMax = zeros(1, 4);  cosSim = [];
for c = 1:4
    cellMax(c) = maxOf(H(c, :)) / (mySum(H(c, :)) + EPS());
    for d = c + 1:4
        cosSim(end + 1) = (H(c, :) * H(d, :)') / (myNorm(H(c, :)) * myNorm(H(d, :)) + EPS()); %#ok<AGROW>
    end
end
hg  = [entropyOf(hp) / myLog(9), meanOf(cellMax), meanOf(cosSim)];

f = [cs, m, ed, mo, gl, fr, tm, la, hg];
names = {'meanR','meanG','meanB','stdR','stdG','stdB', ...
         'meanY','stdY','skewY','kurtY', ...
         'gradMean','edgeDensity','orientDominance','orientEntropy', ...
         'otsuT','phaseArea','elongation','compactness', ...
         'glcmContrast','glcmEnergy','glcmHomogeneity','glcmEntropy','glcmCorrelation', ...
         'lowFreqRatio','spectralAnisotropy', ...
         'kapurT','otsu3MidShare','whiteTopHat','blackTopHat', ...
         'lapAbsMean','lapZeroCross', ...
         'hogEntropy','hogCellDominance','hogCellAgreement'};
end

function H = hogCells(mag, th, nCell, nBin)
% Histogram of oriented gradients (Dalal and Triggs, 2005) on an nCell x nCell grid.
% Unsigned direction in [0, pi), nBin bins; each pixel votes its gradient magnitude,
% split linearly between the two nearest bin centres. The cells form one block,
% normalised with L2-Hys: v = v/|v|, clip at 0.2, renormalise.
a  = myMod(th, PI());  bw = PI() / nBin;
cs = size(mag, 1) / nCell;
H  = zeros(nCell * nCell, nBin);
for r = 1:nCell
    for c = 1:nCell
        ri = (r - 1) * cs + 1:r * cs;  ci = (c - 1) * cs + 1:c * cs;
        am = a(ri, ci);  mm = mag(ri, ci);
        pos = am / bw - 0.5;  b0 = myFloor(pos);  fr = pos - b0;
        b0 = myMod(b0, nBin) + 1;  b1 = myMod(b0, nBin) + 1;
        h = zeros(1, nBin);
        for b = 1:nBin
            h(b) = mySum(mm(b0 == b) .* (1 - fr(b0 == b))) + mySum(mm(b1 == b) .* fr(b1 == b));
        end
        H((r - 1) * nCell + c, :) = h;
    end
end
v = H(:);  v = v / mySqrt(mySum(v.^2) + 1e-12);
v(v > 0.2) = 0.2;  v = v / mySqrt(mySum(v.^2) + 1e-12);
H = reshape(v, size(H));
end

function [Ztr, Zte] = standardiseTrainTest(Ftr, Fte)
% z-scores with the training mean and SD, applied to both sets (no test leakage)
n = size(Ftr, 1);  mu = mySum(Ftr, 1) / n;
sd = mySqrt(mySum((Ftr - mu).^2, 1) / (n - 1));  sd(sd < 1e-12) = 1e-12;
Ztr = (Ftr - mu) ./ sd;  Zte = (Fte - mu) ./ sd;
end

function Ys = preprocess(Y)
% Noise reduction exactly as in the Week 3 and Week 5 labs:
%   3x3 median filter (symmetric padding) removes JPEG speckle but keeps edges,
%   then the 3x3 Gaussian with sigma = sqrt(3),  K(i,j) ~ exp(-(i^2 + j^2) / (2 sigma^2)),
%   normalised to sum 1 and applied with replicate padding (Week 4).
sigma = mySqrt(3);
K = zeros(3);
for i = -1:1
    for j = -1:1
        K(i + 2, j + 2) = myExp(-(i^2 + j^2) / (2 * sigma^2));
    end
end
K  = K / mySum(K(:));
Ys = conv2same(median3(Y), K);
end

function M = median3(A)
% 3x3 median filter. The 9 neighbours of every pixel are stacked as 9 images and
% sorted with element-wise min/max compare-swaps (bubble sort); the 5th is the median.
[h, w] = size(A);
Ap = [A(1, :); A; A(end, :)];  Ap = [Ap(:, 1), Ap, Ap(:, end)];   % symmetric pad, width 1
S = zeros(h, w, 9);  k = 0;
for s = 0:2
    for t = 0:2
        k = k + 1;  S(:, :, k) = Ap(1 + s:h + s, 1 + t:w + t);
    end
end
for i = 1:8
    for j = 1:9 - i
        lo = myMin(S(:, :, j), S(:, :, j + 1));  hi = myMax(S(:, :, j), S(:, :, j + 1));
        S(:, :, j) = lo;  S(:, :, j + 1) = hi;
    end
end
M = S(:, :, 5);
end

function E = greyErode3(A)
% Grey-scale erosion, 3x3 flat square: minimum of the neighbourhood (Week 2).
% Applying it twice equals erosion with a 5x5 square.
[h, w] = size(A);
Ap = [A(1, :); A; A(end, :)];  Ap = [Ap(:, 1), Ap, Ap(:, end)];
E = inf(h, w);
for s = 0:2
    for t = 0:2
        E = myMin(E, Ap(1 + s:h + s, 1 + t:w + t));
    end
end
end

function D = greyDilate3(A)
% Grey-scale dilation, 3x3 flat square: maximum of the neighbourhood (Week 2).
[h, w] = size(A);
Ap = [A(1, :); A; A(end, :)];  Ap = [Ap(:, 1), Ap, Ap(:, end)];
D = -inf(h, w);
for s = 0:2
    for t = 0:2
        D = myMax(D, Ap(1 + s:h + s, 1 + t:w + t));
    end
end
end

function p = greyHistogram(Y)
% Normalised 256-bin histogram of an image with values in [0,1].
q = myFloor(Y(:) * 255);  n = numel(q);
p = zeros(1, 256);
for g = 0:255
    p(g + 1) = mySum(q == g) / n;
end
end

function t = kapurThreshold(Y)
% Kapur maximum-entropy threshold (Week 5): choose k that maximises
%   H_b(k) + H_f(k),  H_b = -sum_{g<=k} (p_g/P_b) ln(p_g/P_b),  H_f likewise above k.
p = greyHistogram(Y);  best = -inf;  t = 0.5;
for k = 1:255
    Pb = mySum(p(1:k));  Pf = 1 - Pb;
    if Pb < 1e-9 || Pf < 1e-9, continue; end
    H = entropyOf(p(1:k) / Pb) + entropyOf(p(k + 1:end) / Pf);
    if H > best, best = H; t = (k - 0.5) / 255; end
end
end

function [t1, t2] = otsu2Thresholds(Y)
% Two-level Otsu (Week 5 multi-level thresholding): over every pair k1 < k2 maximise
% the between-class variance  sigma_B^2 = sum_c w_c (mu_c - mu_T)^2  of the 3 classes.
% Cumulative sums give w_c and mu_c for all pairs at once.
p = greyHistogram(Y);  lv = 0:255;
P = zeros(1, 256);  Sm = zeros(1, 256);  a = 0;  b = 0;
for g = 1:256
    a = a + p(g);  b = b + lv(g) * p(g);  P(g) = a;  Sm(g) = b;
end
muT = Sm(end);
[K2, K1] = myMeshgrid(1:255, 1:255);                     % k1 = last level of class 1
w0 = P(K1);         w1 = P(K2) - P(K1);       w2 = 1 - P(K2);
s0 = Sm(K1);        s1 = Sm(K2) - Sm(K1);     s2 = muT - Sm(K2);
sb = s0.^2 ./ myMax(w0, 1e-12) + s1.^2 ./ myMax(w1, 1e-12) + s2.^2 ./ myMax(w2, 1e-12) - muT^2;
sb(K2 <= K1 | w0 < 1e-9 | w1 < 1e-9 | w2 < 1e-9) = -inf;
k = argmaxLarge(sb(:)');
t1 = (K1(k) - 0.5) / 255;  t2 = (K2(k) - 0.5) / 255;
end

function k = argmaxLarge(v)
% Index of the largest element of a long vector: halve it with element-wise
% max of pairs until one value is left (fast where a scalar loop is slow).
m = v;
while numel(m) > 1
    if myMod(numel(m), 2) == 1, m = [m, -inf]; end
    m = myMax(m(1:2:end), m(2:2:end));
end
k = myFind(v == m, 1);
end

function O = conv2same(A, K)
% 2-D convolution, output the same size as A, replicate padding (Week 4):
%   O(x,y) = sum_s sum_t K(s,t) * A(x - s, y - t)
[h, w] = size(A);  k = (size(K, 1) - 1) / 2;
Ap = [myRepmat(A(1, :), k, 1); A; myRepmat(A(end, :), k, 1)];
Ap = [myRepmat(Ap(:, 1), 1, k), Ap, myRepmat(Ap(:, end), 1, k)];
Kf = K(end:-1:1, end:-1:1);                    % flip kernel = true convolution
O  = zeros(h, w);
for s = 1:size(K, 1)
    for t = 1:size(K, 2)
        O = O + Kf(s, t) * Ap(s:s + h - 1, t:t + w - 1);
    end
end
end

function m = moments(v)
% mean, standard deviation, skewness, kurtosis (population moments)
mu = meanOf(v);  d = v - mu;
s  = mySqrt(meanOf(d.^2));
if s < 1e-12, m = [mu 0 0 3]; return; end
m  = [mu, s, meanOf(d.^3) / s^3, meanOf(d.^4) / s^4];
end

function h = orientationHistogram(mag, th)
% Edge orientation folded to [0, pi) and binned at 0, 45, 90, 135 degrees,
% each pixel weighted by its gradient magnitude; histogram sums to 1.
a  = myMod(th, PI());
bn = myMod(myFloor((a + PI() / 8) / (PI() / 4)), 4) + 1;
h  = zeros(1, 4);
for b = 1:4
    h(b) = mySum(mag(bn == b));
end
h = h / (mySum(h) + EPS());
end

function t = otsuThreshold(Y)
% Otsu: choose t that minimises the within-class variance (Week 5)
%   sigma_W^2(t) = w_b(t) sigma_b^2(t) + w_f(t) sigma_f^2(t)
q = myFloor(Y(:) * 255);  n = numel(q);
p = zeros(1, 256);
for g = 0:255
    p(g + 1) = mySum(q == g) / n;
end
lv = 0:255;  bestW = inf;  t = 0.5;
for k = 1:255
    wb = mySum(p(1:k));  wf = 1 - wb;
    if wb < 1e-9 || wf < 1e-9, continue; end
    mb = mySum(lv(1:k) .* p(1:k)) / wb;
    mf = mySum(lv(k + 1:end) .* p(k + 1:end)) / wf;
    vb = mySum(((lv(1:k) - mb).^2) .* p(1:k)) / wb;
    vf = mySum(((lv(k + 1:end) - mf).^2) .* p(k + 1:end)) / wf;
    sw = wb * vb + wf * vf;
    if sw < bestW, bestW = sw; t = (k - 0.5) / 255; end
end
end

function B = openBinary(B)
% Morphological opening = erosion then dilation with a 3x3 square (Week 2)
B = dilate3(erode3(B));
end

function E = erode3(B)
[h, w] = size(B);  Bp = true(h + 2, w + 2);  Bp(2:h + 1, 2:w + 1) = B;
E = true(h, w);
for s = 0:2
    for t = 0:2
        E = E & Bp(1 + s:h + s, 1 + t:w + t);
    end
end
end

function Dl = dilate3(B)
[h, w] = size(B);  Bp = false(h + 2, w + 2);  Bp(2:h + 1, 2:w + 1) = B;
Dl = false(h, w);
for s = 0:2
    for t = 0:2
        Dl = Dl | Bp(1 + s:h + s, 1 + t:w + t);
    end
end
end

function sh = shapeOf(B)
% Region shape of a binary phase:
%   area        A = share of pixels in the phase
%   elongation  = sqrt(l1 / l2), l1 >= l2 eigenvalues of the 2x2 coordinate covariance
%   compactness = 4 pi A_px / Perim^2 (1 = disc, small = thin or ragged)
[r, c] = myFind2(B);
n = numel(r);
if n < 3, sh = [0, 1, 0]; return; end
mr = meanOf(r);  mc = meanOf(c);
a = meanOf((r - mr).^2);  b = meanOf((r - mr) .* (c - mc));  d = meanOf((c - mc).^2);
root = mySqrt(((a - d) / 2)^2 + b^2);
l1 = (a + d) / 2 + root;  l2 = (a + d) / 2 - root;
el = mySqrt(l1 / myMax(l2, 1e-6));
perim = mySum(mySum(B & ~erode3(B)));                         % boundary pixels
sh = [n / numel(B), myMin(el, 50), 4 * PI() * n / myMax(perim, 1)^2];
end

function g = glcmFeatures(Y, Lv)
% Grey-level co-occurrence matrix, Lv levels, offsets 0, 45, 90, 135 degrees,
% made symmetric and normalised; then Haralick-style statistics.
q = myMin(myFloor(Y * Lv), Lv - 1) + 1;
[h, w] = size(q);
offs = [0 1; -1 1; -1 0; -1 -1];
Pm = zeros(Lv);
for o = 1:4
    dr = offs(o, 1);  dc = offs(o, 2);
    r1 = myMax(1, 1 - dr):myMin(h, h - dr);  c1 = myMax(1, 1 - dc):myMin(w, w - dc);
    a  = q(r1, c1);  b = q(r1 + dr, c1 + dc);
    idx = (a(:) - 1) * Lv + b(:);
    for v = 1:Lv * Lv
        Pm(v) = Pm(v) + mySum(idx == v);
    end
end
Pm = Pm + Pm';  Pm = Pm / mySum(Pm(:));
[J, Ii] = myMeshgrid(1:Lv, 1:Lv);   % note: Pm(v) fills column-major, symmetric anyway
mi = mySum(mySum(Ii .* Pm));  mj = mySum(mySum(J .* Pm));
si = mySqrt(mySum(mySum((Ii - mi).^2 .* Pm)));  sj = mySqrt(mySum(mySum((J - mj).^2 .* Pm)));
nz = Pm(Pm > 0);
g = [mySum(mySum((Ii - J).^2 .* Pm)), ...                       % contrast
     mySum(mySum(Pm.^2)), ...                                   % energy
     mySum(mySum(Pm ./ (1 + myAbs(Ii - J)))), ...                 % homogeneity
     -mySum(nz .* myLog(nz)), ...                               % entropy
     mySum(mySum((Ii - mi) .* (J - mj) .* Pm)) / myMax(si * sj, 1e-12)];   % correlation
end

function Sp = dftPower(Y)
% |F|^2 of the 2-D DFT F = W (Y - mean) W.',  W(k,n) = e^(-2 pi i k n / N).
% With C = cos(2 pi k n / N) and S = sin(2 pi k n / N), W = C - iS, so
%   real(F) = C Y C' - S Y S'  and  imag(F) = -(C Y S' + S Y C'),
% and every step stays in real numbers. k n is reduced mod N first, so each
% angle lies in [0, 2 pi).
N = size(Y, 1);  n = 0:N - 1;
[Sn, Cn] = mySinCos(2 * PI() * myMod((n') * n, N) / N);
Y0 = Y - meanOf(Y(:));
Fr = Cn * Y0 * Cn.' - Sn * Y0 * Sn.';
Fi = -(Cn * Y0 * Sn.' + Sn * Y0 * Cn.');
Sp = Fr .^ 2 + Fi .^ 2;
end

function fr = fourierFeatures(Y)
% lowFreqRatio       = energy with radius <= N/8 / total energy (DC removed)
% spectralAnisotropy = largest share of energy in one 45-degree direction sector
N = size(Y, 1);  n = 0:N - 1;
Sp = dftPower(Y);
u = myMod(n + N / 2, N) - N / 2;                 % signed frequency index
[U, V] = myMeshgrid(u, u);
rad = mySqrt(U.^2 + V.^2);
tot = mySum(Sp(:)) + EPS();
ang = myMod(myAtan2(V, U), PI());
sec = myMod(myFloor((ang + PI() / 8) / (PI() / 4)), 4) + 1;
e = zeros(1, 4);
for b = 1:4
    e(b) = mySum(Sp(sec == b & rad > 0));
end
fr = [mySum(Sp(rad <= N / 8)) / tot, maxOf(e / (mySum(e) + EPS()))];
end

%% =====================================================================
%%                   statistics helpers (hand-written)
%% =====================================================================
function mu = meanOf(v)
mu = mySum(v(:)) / numel(v);
end

function [m, idx] = maxOf(v)
m = v(1);  idx = 1;
for k = 2:numel(v)
    if v(k) > m, m = v(k); idx = k; end
end
end

function H = entropyOf(p)
p = p(p > 0);  H = -mySum(p .* myLog(p));
end

function s = mySort(x)
% Bottom-up merge sort, ascending.
x = x(:)';  n = numel(x);  w = 1;
while w < n
    out = x;
    for lo = 1:2 * w:n
        mid = myMin(lo + w - 1, n);  hi = myMin(lo + 2 * w - 1, n);
        i = lo;  j = mid + 1;  k = lo;
        while i <= mid && j <= hi
            if x(i) <= x(j), out(k) = x(i); i = i + 1; else, out(k) = x(j); j = j + 1; end
            k = k + 1;
        end
        while i <= mid, out(k) = x(i); i = i + 1; k = k + 1; end
        while j <= hi,  out(k) = x(j); j = j + 1; k = k + 1; end
    end
    x = out;  w = 2 * w;
end
s = x;
end

function q = quantileOf(sorted, p)
% Linear-interpolated quantile of an already sorted vector.
n = numel(sorted);  h = (n - 1) * p + 1;
lo = myFloor(h);  hi = myMin(lo + 1, n);
q = sorted(lo) + (h - lo) * (sorted(hi) - sorted(lo));
end

function out = describe(v)
% [mean median std skewness kurtosis min max], std with n-1
v = v(:);  n = numel(v);  s = mySort(v);
mu = meanOf(v);  d = v - mu;
sd = mySqrt(mySum(d.^2) / (n - 1));
m2 = meanOf(d.^2);
out = [mu, quantileOf(s, 0.5), sd, meanOf(d.^3) / m2^1.5, meanOf(d.^4) / m2^2, s(1), s(end)];
end

function d = cohenD(a, b)
% Effect size: difference of means over the pooled standard deviation
na = numel(a);  nb = numel(b);
va = mySum((a - meanOf(a)).^2) / (na - 1);  vb = mySum((b - meanOf(b)).^2) / (nb - 1);
d = (meanOf(a) - meanOf(b)) / mySqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2));
end

function [t, df, lp, lo, hi] = welchT(a, b)
% Welch two-sample t-test (unequal variances), two-sided.
%   t  = (mean_a - mean_b) / se,   se = sqrt(s_a^2/n_a + s_b^2/n_b)
%   df = se^4 / ((s_a^2/n_a)^2/(n_a-1) + (s_b^2/n_b)^2/(n_b-1))   (Welch-Satterthwaite)
%   95 % CI of the difference = diff +/- t_{0.975,df} * se
na = numel(a);  nb = numel(b);
va = mySum((a - meanOf(a)).^2) / (na - 1);  vb = mySum((b - meanOf(b)).^2) / (nb - 1);
se = mySqrt(va / na + vb / nb);
dm = meanOf(a) - meanOf(b);
t  = dm / se;
df = (va / na + vb / nb)^2 / ((va / na)^2 / (na - 1) + (vb / nb)^2 / (nb - 1));
lp = log10TwoSidedT(t, df);
tc = tCritical(0.05, df);
lo = dm - tc * se;  hi = dm + tc * se;
end

function lp = log10TwoSidedT(t, df)
% Two-sided p-value of Student's t as log10:  p = I_x(df/2, 1/2),  x = df/(df + t^2),
% where I is the regularised incomplete beta function. Logs avoid underflow for huge |t|.
x = df / (df + t^2);  a = df / 2;  b = 0.5;
if x < (a + 1) / (a + b + 2)
    lI = logGamma(a + b) - logGamma(a) - logGamma(b) + a * myLog(x) + b * myLog(1 - x) + ...
         myLog(betaCF(x, a, b) / a);
else
    bt = myExp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * myLog(x) + b * myLog(1 - x));
    lI = myLog(myMax(1 - bt * betaCF(1 - x, b, a) / b, 1e-300));
end
lp = lI / myLog(10);
end

function h = betaCF(x, a, b)
% Continued fraction for the incomplete beta function (modified Lentz method).
tiny = 1e-300;  qab = a + b;  qap = a + 1;  qam = a - 1;
c = 1;  d = 1 - qab * x / qap;
if myAbs(d) < tiny, d = tiny; end
d = 1 / d;  h = d;
for m = 1:500
    m2 = 2 * m;
    aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d;  if myAbs(d) < tiny, d = tiny; end
    c = 1 + aa / c;  if myAbs(c) < tiny, c = tiny; end
    d = 1 / d;  h = h * d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d;  if myAbs(d) < tiny, d = tiny; end
    c = 1 + aa / c;  if myAbs(c) < tiny, c = tiny; end
    d = 1 / d;  del = d * c;  h = h * del;
    if myAbs(del - 1) < 1e-15, break; end
end
end

function g = logGamma(x)
% log Gamma(x), x > 0, by the Lanczos approximation (g = 5, six terms; Press et al., 2007),
% relative error below 2e-10.
c = [76.18009172947146, -86.50532032941677, 24.01409824083091, ...
     -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
tmp = x + 5.5;  tmp = tmp - (x + 0.5) * myLog(tmp);
ser = 1.000000000190015;
for j = 1:6, ser = ser + c(j) / (x + j); end
g = -tmp + myLog(2.5066282746310005 * ser / x);
end

function le = logErfc(x)
% log erfc(x) for x >= 0 by the Chebyshev-fitted formula of Press et al. (2007),
% erfc(x) = u exp(-x^2 - 1.26551223 + u(1.00002368 + ...)),  u = 1/(1 + x/2),
% relative error below 1.2e-7. Working in logs keeps tiny tails (p ~ 1e-100) from underflowing.
u = 1 / (1 + 0.5 * x);
c = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, ...
     0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
pol = c(10);
for j = 9:-1:1, pol = c(j) + u * pol; end
le = myLog(u) - x ^ 2 + pol;
end

function tc = tCritical(alpha, df)
% t value whose two-sided p equals alpha, found by bisection on the p-value.
lo = 0;  hi = 100;
for it = 1:200
    mid = (lo + hi) / 2;
    if 10^log10TwoSidedT(mid, df) > alpha, lo = mid; else, hi = mid; end
end
tc = (lo + hi) / 2;
end

function [U, z, lp, rb] = mannWhitney(a, b)
% Mann-Whitney U test (two-sided), normal approximation with tie correction.
%   U = R_a - n_a(n_a+1)/2,  z = (U - n_a n_b/2) / sigma_U,
%   sigma_U^2 = n_a n_b/12 * ((n+1) - sum(t^3 - t)/(n(n-1)))
%   rank-biserial r = 2U/(n_a n_b) - 1  (effect size, -1..1)
na = numel(a);  nb = numel(b);  n = na + nb;
[s, idx] = mySortIdx([a(:); b(:)]);
r = zeros(1, n);  tieSum = 0;  i = 1;
while i <= n                                  % average ranks over runs of ties
    j = i;
    while j < n && s(j + 1) == s(i), j = j + 1; end
    r(idx(i:j)) = (i + j) / 2;
    tl = j - i + 1;  tieSum = tieSum + tl^3 - tl;
    i = j + 1;
end
U  = mySum(r(1:na)) - na * (na + 1) / 2;
sg = mySqrt(na * nb / 12 * ((n + 1) - tieSum / (n * (n - 1))));
z  = (U - na * nb / 2) / sg;
lp = logErfc(myAbs(z) / mySqrt(2)) / myLog(10);    % two-sided normal tail, p = erfc(|z|/sqrt 2)
rb = 2 * U / (na * nb) - 1;
end

function [x, idx] = mySortIdx(x)
% Bottom-up merge sort (ascending) that also returns the original positions.
x = x(:)';  n = numel(x);  idx = 1:n;  w = 1;
while w < n
    ox = x;  oi = idx;
    for lo = 1:2 * w:n
        mid = myMin(lo + w - 1, n);  hi = myMin(lo + 2 * w - 1, n);
        i = lo;  j = mid + 1;  k = lo;
        while i <= mid && j <= hi
            if x(i) <= x(j), ox(k) = x(i); oi(k) = idx(i); i = i + 1;
            else, ox(k) = x(j); oi(k) = idx(j); j = j + 1; end
            k = k + 1;
        end
        while i <= mid, ox(k) = x(i); oi(k) = idx(i); i = i + 1; k = k + 1; end
        while j <= hi,  ox(k) = x(j); oi(k) = idx(j); j = j + 1; k = k + 1; end
    end
    x = ox;  idx = oi;  w = 2 * w;
end
end

function s = pText(lp)
% Format a log10 p-value for a plot label.
if lp < -300, s = '< 1e-300'; else, s = sprintf('= %.1e', 10^lp); end
end

function Z = zscore(F)
% Standardise every column: z = (x - mu) / sigma
Z = zeros(size(F));
for j = 1:size(F, 2)
    v = F(:, j);  mu = meanOf(v);  sd = mySqrt(mySum((v - mu).^2) / (numel(v) - 1));
    Z(:, j) = (v - mu) / myMax(sd, 1e-12);
end
end

function [V, lam] = jacobiEig(A)
% Cyclic Jacobi rotations diagonalise a symmetric matrix: A = V diag(lam) V'
n = size(A, 1);  V = myEye(n);
for sweep = 1:100
    off = 0;
    for p = 1:n - 1
        for q = p + 1:n
            off = off + A(p, q)^2;
        end
    end
    if off < 1e-22, break; end
    for p = 1:n - 1
        for q = p + 1:n
            if myAbs(A(p, q)) < 1e-15, continue; end
            theta = (A(q, q) - A(p, p)) / (2 * A(p, q));
            t = 1 / (myAbs(theta) + mySqrt(theta^2 + 1));
            if theta < 0, t = -t; end
            c = 1 / mySqrt(t^2 + 1);  s = t * c;
            Jr = myEye(n);  Jr(p, p) = c;  Jr(q, q) = c;  Jr(p, q) = s;  Jr(q, p) = -s;
            A = Jr' * A * Jr;  V = V * Jr;
        end
    end
end
lam = zeros(n, 1);
for k = 1:n, lam(k) = A(k, k); end
end

function order = descendingOrder(v)
% Indices that sort v from largest to smallest (selection sort).
n = numel(v);  order = 1:n;  v = v(:)';
for i = 1:n - 1
    [~, k] = maxOf(v(i:n));  k = k + i - 1;
    t = v(i); v(i) = v(k); v(k) = t;
    t = order(i); order(i) = order(k); order(k) = t;
end
end

function [x, d] = kde(v, nGrid)
% Gaussian kernel density estimate, Silverman bandwidth h = 1.06 sigma n^(-1/5)
v = v(:);  n = numel(v);
sd = mySqrt(mySum((v - meanOf(v)).^2) / (n - 1));
h = myMax(1.06 * sd * n^(-1 / 5), 1e-9);
s = mySort(v);
x = myLinspace(s(1), s(end), nGrid);
d = zeros(1, nGrid);
for k = 1:nGrid
    d(k) = mySum(myExp(-0.5 * ((x(k) - v) / h).^2)) / (n * h * mySqrt(2 * PI()));
end
end

%% =====================================================================
%%                     TASK 5: figures
%% =====================================================================
function saveFig(fig, folder, name)
print(fig, fullfile(folder, [name '.png']), '-dpng', '-r150');
close(fig);
end

function plotDataset(dataDir, out, cand, sel, y, COL6, NAMES6, pixCount, pureCount, P)
% Fig 1: example image, its mask, and the patches taken from it.
% Fig 2: class pixel share and pure-patch availability.
imgId = mode1(cand(sel, 1));
I = imread(fullfile(dataDir, 'images', sprintf('image%04d.jpg', imgId)));
M = imread(fullfile(dataDir, 'masks',  sprintf('mask%04d.png',  imgId)));
fig = figure('visible', 'off', 'position', [50 50 1400 620]);
subplot(1, 2, 1); image(I); axis image off; hold on;
title(sprintf('Image %04d with sampled patches (cyan = road, purple = building)', imgId));
for j = 1:numel(sel)
    if cand(sel(j), 1) ~= imgId, continue; end
    if y(j) == 1, ec = COL6(3, :) / 255; else, ec = [0.75 0.35 1]; end
    rectangle('position', [cand(sel(j), 3), cand(sel(j), 2), P, P], 'edgecolor', ec, 'linewidth', 1.5);
end
subplot(1, 2, 2); image(M); axis image off; title('Ground-truth mask');
hold on;
for c = 1:6
    plot(nan, nan, 's', 'markersize', 12, 'markerfacecolor', COL6(c, :) / 255, ...
         'markeredgecolor', 'k');
end
legend(NAMES6, 'location', 'eastoutside');
saveFig(fig, out, 'fig1_example_image_mask');

fig = figure('visible', 'off', 'position', [50 50 1300 480]);
subplot(1, 2, 1);
share = 100 * pixCount / mySum(pixCount);
colourBars(share, COL6 / 255);
set(gca, 'xticklabel', NAMES6);  ylabel('Share of labelled pixels (%)');
title('Pixel share per class (202 valid masks)');
for c = 1:6, text(c, share(c) + 1, sprintf('%.1f%%', share(c)), 'horizontalalignment', 'center'); end
subplot(1, 2, 2);
colourBars(myLog10(myMax(pureCount, 1)), COL6 / 255);  ylim([0 6]);
set(gca, 'xticklabel', NAMES6);  ylabel('log_{10}(number of pure 64x64 patches)');
title('Pure patches available (\geq 60% one class)');
for c = 1:6, text(c, myLog10(myMax(pureCount(c), 1)) + 0.12, sprintf('%d', pureCount(c)), 'horizontalalignment', 'center'); end
saveFig(fig, out, 'fig2_class_balance');
end

function colourBars(v, colours)
% one filled rectangle per class, each in its mask colour
hold on;
for c = 1:numel(v)
    fill([c - 0.35, c + 0.35, c + 0.35, c - 0.35], [0 0 v(c) v(c)], colours(c, :), 'edgecolor', 'k');
end
set(gca, 'xtick', 1:numel(v));  xlim([0.4 numel(v) + 0.6]);
end

function datasetFigure(dataDir, cand, sel, X, y, P, cr, cb, out)
% The data at a glance: one source image with its sampled patches, its mask,
% and six road and six building patches from the balanced sample.
src = cand(sel, 1);  nR = zeros(1, myMax(src));  nB = nR;
for j = 1:numel(sel)
    if y(j) == 1, nR(src(j)) = nR(src(j)) + 1; else, nB(src(j)) = nB(src(j)) + 1; end
end
[~, id] = maxOf(nR .* nB);                       % an image rich in both classes
I = imread(fullfile(dataDir, 'images', sprintf('image%04d.jpg', id)));
M = imread(fullfile(dataDir, 'masks',  sprintf('mask%04d.png',  id)));
try, set(groot, 'defaultFigureTheme', 'light'); catch, end
fig = figure('Visible', 'off', 'Position', [0 0 1200 800], 'Color', 'w');
subplot(4, 6, [1 2 3 7 8 9]);  image(I);  axis image off;  hold on
title('Source image (road and building patches boxed)', 'Color', 'k');
for j = myFind(src == id)'
    ec = cb;  if y(j) == 1, ec = cr; end
    rectangle('Position', [cand(sel(j), 3), cand(sel(j), 2), P, P], 'EdgeColor', ec, 'LineWidth', 1.5);
end
subplot(4, 6, [4 5 6 10 11 12]);  image(M);  axis image off;  title('Its mask (colour = class)', 'Color', 'k');
ir = myFind(y == 1);  ib = myFind(y == 0);
for k = 1:6
    subplot(4, 6, 12 + k);  image(X(:, :, :, ir(k * 61)));  axis image off
    if k == 1, title('road patches', 'Color', 'k'); end
    subplot(4, 6, 18 + k);  image(X(:, :, :, ib(k * 61)));  axis image off
    if k == 1, title('building patches', 'Color', 'k'); end
end
saveFig(fig, out, 'f0_dataset');
end

function u = uniqueInts(v)
% sorted distinct values of a vector of positive integers (counting method)
seen = false(1, myMax(v));  seen(v) = true;  u = myFind(seen);
end

function m = mode1(v)
% most frequent value of a vector of positive integers
cnt = zeros(1, myMax(v));
for k = 1:numel(v), cnt(v(k)) = cnt(v(k)) + 1; end
[~, m] = maxOf(cnt);
end

function plotSamples(X, y, out)
% Fig 3: 10 random road and 10 random building patches.
ir = myFind(y == 1);  ib = myFind(y == 0);
fig = figure('visible', 'off', 'position', [50 50 1300 300]);
for k = 1:10
    subplot(2, 10, k);      image(X(:, :, :, ir(k * 7)));  axis image off;
    if k == 1, title('Road'); end
    subplot(2, 10, 10 + k); image(X(:, :, :, ib(k * 7)));  axis image off;
    if k == 1, title('Building'); end
end
saveFig(fig, out, 'fig3_sample_patches');
end

function plotHistograms(X, y, out, cr, cb)
% Fig 4: pixel-intensity distributions per class for R, G, B and luminance.
ch = {'Red', 'Green', 'Blue', 'Luminance Y'};
fig = figure('visible', 'off', 'position', [50 50 1300 330]);
D = double(X) / 255;
Yl = 0.299 * D(:, :, 1, :) + 0.587 * D(:, :, 2, :) + 0.114 * D(:, :, 3, :);
for b = 1:4
    subplot(1, 4, b); hold on;
    for k = [1 0]
        if b < 4, v = D(:, :, b, y == k); else, v = Yl(:, :, 1, y == k); end
        v = myFloor(v(:) * 31.999);
        h = zeros(1, 32);
        for g = 0:31, h(g + 1) = mySum(v == g); end
        h = h / mySum(h);
        xs = ((0:31) + 0.5) / 32;
        if k == 1, c = cr; else, c = cb; end
        fill([xs(1) xs xs(end)], [0 h 0], c, 'facealpha', 0.45, 'edgecolor', c);
    end
    title(ch{b}); xlabel('Intensity (0-1)'); ylabel('Probability'); xlim([0 1]);
    if b == 1, legend({'Road', 'Building'}); end
end
saveFig(fig, out, 'fig4_intensity_histograms');
end

function plotPipeline(X, y, out)
% Fig 5: the feature-engineering pipeline on one road and one building patch.
ir = myFind(y == 1);  ib = myFind(y == 0);
ids = [ir(3), ib(3)];
lab = {'Road', 'Building'};
fig = figure('visible', 'off', 'position', [50 50 1900 440]);
cols = {'RGB patch', 'Median + Gaussian Y', 'Sobel magnitude', '|Laplacian|', 'Otsu binary', ...
        'Opened (3x3)', 'Black top-hat', 'log |DFT| (centred)', 'GLCM (8 levels)', 'HOG 2x2 cells x 9 bins'};
for r = 1:2
    I = double(X(:, :, :, ids(r))) / 255;
    Y = 0.299 * I(:, :, 1) + 0.587 * I(:, :, 2) + 0.114 * I(:, :, 3);
    Ys = preprocess(Y);
    TH = greyErode3(greyErode3(greyDilate3(greyDilate3(Ys)))) - Ys;
    Gx = conv2same(Ys, [-1 0 1; -2 0 2; -1 0 1]);  Gy = conv2same(Ys, [-1 -2 -1; 0 0 0; 1 2 1]);
    B = Ys > otsuThreshold(Ys);
    N = size(Ys, 1);
    F = mySqrt(dftPower(Ys));
    F = F([N / 2 + 1:N, 1:N / 2], [N / 2 + 1:N, 1:N / 2]);
    q = myMin(myFloor(Ys * 8), 7) + 1;  G = zeros(8);
    a = q(:, 1:end - 1);  b = q(:, 2:end);
    for k = 1:numel(a), G(a(k), b(k)) = G(a(k), b(k)) + 1; end
    Lp = myAbs(conv2same(Ys, [0 1 0; 1 -4 1; 0 1 0]));
    Hg = hogCells(mySqrt(Gx.^2 + Gy.^2), myAtan2(Gy, Gx), 2, 9);          % rows = cells, cols = bins
    panels = {X(:, :, :, ids(r)), Ys, mySqrt(Gx.^2 + Gy.^2), Lp, B, openBinary(B), TH, myLog(1 + F), G + G', Hg};
    for c = 1:10
        subplot(2, 10, (r - 1) * 10 + c);
        if c == 1, image(panels{c}); else, imagesc(panels{c}); end
        if c == 10, axis normal off; else, axis image off; end
        colormap(gray);
        if r == 1, title(cols{c}, 'fontsize', 9); end
        if c == 1, text(-20, 32, lab{r}, 'rotation', 90, 'horizontalalignment', 'center', 'fontweight', 'bold'); end
    end
end
saveFig(fig, out, 'fig5_feature_pipeline');
end

function plotViolins(FEAT, y, names, D, LPT, LPU, out, cr, cb)
% Fig 6: violin + box + median + mean for the 8 features with the largest |Cohen's d|,
% titled with the effect size and the Welch t and Mann-Whitney p-values.
order = descendingOrder(myAbs(D));
top = order(1:8);
fig = figure('visible', 'off', 'position', [50 50 1400 640]);
for s = 1:8
    f = top(s);
    subplot(2, 4, s); hold on;
    for k = 1:2
        v = FEAT(y == (k == 1), f);
        if k == 1, c = cr; else, c = cb; end
        [xg, d] = kde(v, 80);
        w = 0.38 * d / myMax(d);
        fill([k - w, k + w(end:-1:1)], [xg, xg(end:-1:1)], c, 'facealpha', 0.45, 'edgecolor', c);
        sv = mySort(v);
        q1 = quantileOf(sv, 0.25);  q2 = quantileOf(sv, 0.5);  q3 = quantileOf(sv, 0.75);
        patch([k - 0.06, k + 0.06, k + 0.06, k - 0.06], [q1 q1 q3 q3], 'w', 'edgecolor', 'k');
        plot([k - 0.06, k + 0.06], [q2 q2], 'k', 'linewidth', 2);
        plot(k, meanOf(v), 'kd', 'markerfacecolor', 'y', 'markersize', 5);
    end
    set(gca, 'xtick', [1 2], 'xticklabel', {'Road', 'Building'});  xlim([0.4 2.6]);
    title({sprintf('%s   (d = %.2f)', names{f}, D(f)), ...
           sprintf('Welch p %s,  M-W p %s', pText(LPT(f)), pText(LPU(f)))}, ...
          'interpreter', 'none', 'fontsize', 9);
end
saveFig(fig, out, 'fig6_feature_violins');
end

function plotCorrelation(C, names, out)
% Fig 7: feature correlation heat map (motivates PCA / feature selection).
fig = figure('visible', 'off', 'position', [50 50 900 800]);
imagesc(C, [-1 1]); axis image;
n = 64;  t = myLinspace(0, 1, n)';
colormap([[t; ones(n, 1)], [t; 1 - t], [ones(n, 1); 1 - t]]);   % blue-white-red
set(gca, 'xtick', 1:numel(names), 'ytick', 1:numel(names), 'fontsize', 8);
lbl = cell(1, numel(names));
for k = 1:numel(names), lbl{k} = sprintf('%d %s', k, names{k}); end
set(gca, 'yticklabel', lbl);  xlabel('Feature number');
set(gca, 'position', [0.22 0.1 0.6 0.8]);
colorbar('position', [0.88 0.1 0.03 0.8]);
title(sprintf('Correlation between the %d engineered features', numel(names)));
saveFig(fig, out, 'fig7_feature_correlation');
end

function plotPCA(PC, ex, y, pOut, out, cr, cb)
% Fig 8: scree + 2-D PC scatter.  Fig 9: 3-D PC scatter (overlap in one view).
fig = figure('visible', 'off', 'position', [50 50 1300 500]);
subplot(1, 2, 1);
cum = zeros(size(ex));  acc = 0;
for k = 1:numel(ex), acc = acc + ex(k); cum(k) = acc; end
bar(100 * ex(1:10), 'facecolor', [0.12 0.44 0.55]); hold on;
plot(1:10, 100 * cum(1:10), 'o-', 'color', [0.99 0.64 0.07], 'linewidth', 2);
xlabel('Principal component'); ylabel('Variance explained (%)');
legend({'Each PC', 'Cumulative'}, 'location', 'east'); title('PCA scree plot');
subplot(1, 2, 2); hold on;
scatter(PC(y == 0, 1), PC(y == 0, 2), 14, cb, 'filled', 'markerfacealpha', 0.5);
scatter(PC(y == 1, 1), PC(y == 1, 2), 14, cr, 'filled', 'markerfacealpha', 0.6);
xlabel(sprintf('PC1 (%.1f%%)', 100 * ex(1))); ylabel(sprintf('PC2 (%.1f%%)', 100 * ex(2)));
legend({'Building', 'Road'}); title('Patches in PC1-PC2 space');
saveFig(fig, out, 'fig8_pca_2d');

% Fig 9 encodes five variables in one 3-D view: PC1-PC3 (position), class (colour),
% model confidence |2 P(road) - 1| (marker size); rings mark the class centroids.
fig = figure('visible', 'off', 'position', [50 50 900 750]); hold on;
conf = myAbs(2 * pOut - 1);
for cls = [0 1]
    m = y == cls;
    if cls == 1, c = cr; else, c = cb; end
    scatter3(PC(m, 1), PC(m, 2), PC(m, 3), 4 + 34 * conf(m), c, 'filled', 'markerfacealpha', 0.35);
end
lbl = {'building centroid', 'road centroid'};
for cls = [0 1]
    m = y == cls;
    if cls == 1, c = cr; else, c = cb; end
    ctr = [meanOf(PC(m, 1)), meanOf(PC(m, 2)), meanOf(PC(m, 3))];
    scatter3(ctr(1), ctr(2), ctr(3), 420, c, 'filled', 'markeredgecolor', 'k', 'linewidth', 2.5);
    if cls == 1, ha = 'right'; else, ha = 'left'; end         % road label left, building right
    text(ctr(1), ctr(2), ctr(3) + 3.5, lbl{cls + 1}, 'fontweight', 'bold', 'fontsize', 11, ...
         'horizontalalignment', ha, 'backgroundcolor', 'w', 'edgecolor', c);
end
xlabel(sprintf('PC1 (%.1f%%)', 100 * ex(1))); ylabel(sprintf('PC2 (%.1f%%)', 100 * ex(2)));
zlabel(sprintf('PC3 (%.1f%%)', 100 * ex(3)));
legend({'Building', 'Road'}, 'location', 'northeast');
grid on; view(25, 24);                                  % looks across the PC1-PC2 class axis
title({'3-D feature space: first three principal components', ...
       'marker size = model confidence |2P(road) - 1| (out-of-fold)'});
saveFig(fig, out, 'fig9_pca_3d');
end

function plotViolinsOneAxis(FEAT, y, names, D, LPT, LPU, out, cr, cb)
% Fig 11: the 8 features with the largest |Cohen's d| on ONE axis. Each feature is
% rescaled by its own z-score, z = (x - mu)/sigma, so different units share a scale.
% Split violins (road left, building right), IQR box, median bar, mean diamond,
% and the effect size and the larger of the two test p-values above each pair.
Z = zscore(FEAT);
order = descendingOrder(myAbs(D));  top = order(1:8);
fig = figure('visible', 'off', 'position', [50 50 1500 620]); hold on;
plot([0.4 8.6], [0 0], ':', 'color', [0.6 0.6 0.6]);
for s = 1:8
    f = top(s);
    for k = 1:2                                   % k = 1 road (left), 2 building (right)
        v = Z(y == (k == 1), f);
        v = v(myAbs(v) <= 4);                       % clip extreme tails for the plot only
        if k == 1, c = cr; side = -1; else, c = cb; side = 1; end
        [xg, d] = kde(v, 80);
        w = 0.42 * d / maxOf(d);
        fill([s + 0 * w, s + side * w(end:-1:1)], [xg, xg(end:-1:1)], c, ...
             'facealpha', 0.7, 'edgecolor', c);
        sv = mySort(v);
        q1 = quantileOf(sv, 0.25);  q2 = quantileOf(sv, 0.5);  q3 = quantileOf(sv, 0.75);
        xc = s + side * 0.1;
        patch([xc - 0.04, xc + 0.04, xc + 0.04, xc - 0.04], [q1 q1 q3 q3], 'w', 'edgecolor', 'k');
        plot([xc - 0.04, xc + 0.04], [q2 q2], 'k', 'linewidth', 2);
        plot(xc, meanOf(v), 'kd', 'markerfacecolor', 'y', 'markersize', 6);
    end
    lp = LPT(f);  if LPU(f) > lp, lp = LPU(f); end          % report the weaker test
    text(s, 4.55, sprintf('d = %+.2f', D(f)), 'horizontalalignment', 'center', ...
         'fontweight', 'bold', 'fontsize', 10);
    text(s, 4.15, sprintf('p < 1e%d', -myFloor(-lp)), 'horizontalalignment', 'center', 'fontsize', 9);
end
set(gca, 'xtick', 1:8, 'xticklabel', names(top), 'fontsize', 10);
xlim([0.4 8.6]);  ylim([-4.2 5]);  ylabel('z-score  (x - \mu) / \sigma');
h1 = fill(nan, nan, cr);  h2 = fill(nan, nan, cb);
legend([h1 h2], {'Road (left half)', 'Building (right half)'}, 'location', 'southeast');
title('Top 8 features on one axis: box = IQR, bar = median, diamond = mean, d = Cohen''s d');
saveFig(fig, out, 'fig11_violins_one_axis');
end

function [fpr, tpr, auc] = rocCurve(p, y)
% ROC curve: sort scores from high to low and step the threshold down,
% TPR = TP/P, FPR = FP/N; AUC by the trapezoid rule. Tied scores share one
% threshold, so a group of ties is one diagonal step (k-NN, naive Bayes and
% tree scores have many ties; stepping through them one by one inflates the AUC).
[ps, idx] = mySortIdx(-p(:)');
yy = reshape(y(idx) == 1, 1, []);            % row vector of labels, best score first
P = mySum(yy);  Nn = numel(yy) - P;
cut = [ps(1:end - 1) ~= ps(2:end), true];   % last position of each tied group
tp = myCumsum(double(yy));  fp = myCumsum(double(~yy));
tpr = [0, tp(cut) / P];
fpr = [0, fp(cut) / Nn];
auc = mySum((fpr(2:end) - fpr(1:end - 1)) .* (tpr(2:end) + tpr(1:end - 1)) / 2);
end

function [lo, hi] = aucCI(A, n1, n0)
% Hanley & McNeil (1982) standard error of the AUC, 95 % normal interval.
q1 = A / (2 - A);  q2 = 2 * A^2 / (1 + A);
se = mySqrt((A * (1 - A) + (n1 - 1) * (q1 - A^2) + (n0 - 1) * (q2 - A^2)) / (n1 * n0));
lo = A - 1.96 * se;  hi = A + 1.96 * se;
if hi > 1, hi = 1; end
end

function [lo, hi] = wilsonCI(k, n)
% Wilson score 95 % interval for a proportion k/n (z = 1.96).
z = 1.96;  ph = k / n;
c = (ph + z^2 / (2 * n)) / (1 + z^2 / n);
h = z * mySqrt(ph * (1 - ph) / n + z^2 / (4 * n^2)) / (1 + z^2 / n);
lo = c - h;  hi = c + h;
end

function lp = log10BinomTail(k, n)
% Exact one-sided binomial test of H0: success rate 0.5,  p = P(X >= k), X ~ Bin(n, 0.5).
% log C(n, i) from cumulative sums of logs, then log-sum-exp to avoid underflow.
lf = [0, myCumsum(myLog(1:n))];                       % lf(i + 1) = log(i!)
lt = zeros(1, n - k + 1);
for i = k:n
    lt(i - k + 1) = lf(n + 1) - lf(i + 1) - lf(n - i + 1) - n * myLog(2);
end
m = maxOf(lt);
lp = (m + myLog(mySum(myExp(lt - m)))) / myLog(10);
end

function plotROC(fpr, tpr, auc, lo, hi, spec, rec, out)
% Fig 12: out-of-fold ROC curve of the white-box model, chance line and the
% operating point used for the confusion matrix (threshold 0.5).
fig = figure('visible', 'off', 'position', [50 50 620 560]); hold on;
fill([fpr, 1], [tpr, 0], [0.43 0.76 0.89], 'facealpha', 0.25, 'edgecolor', 'none');
plot(fpr, tpr, '-', 'color', [0.12 0.44 0.55], 'linewidth', 2.5);
plot([0 1], [0 1], 'k--');
plot(1 - spec, rec, 'o', 'markersize', 10, 'markerfacecolor', [0.99 0.64 0.07], 'markeredgecolor', 'k');
text(1 - spec + 0.04, rec - 0.05, 'threshold 0.5', 'fontsize', 10);
axis square;  xlim([0 1]);  ylim([0 1]);  grid on;
xlabel('False-positive rate (1 - specificity)');  ylabel('True-positive rate (recall)');
title(sprintf('ROC, grouped 5-fold CV: AUC = %.3f (95%% CI %.3f-%.3f)', auc, lo, hi));
saveFig(fig, out, 'fig12_roc');
end

%% =====================================================================
%%            XAI preview: white-box model and explanations
%% =====================================================================
function mdl = trainLogReg(F, y, lambda)
% Logistic regression by batch gradient descent on standardised features.
%   loss = mean( -y log p - (1-y) log(1-p) ) + lambda/2 |w|^2
%   grad_w = Z'(p - y)/n + lambda w,   grad_b = mean(p - y)
n = size(F, 1);  nF = size(F, 2);
mu = zeros(1, nF);  sd = zeros(1, nF);
for j = 1:nF
    mu(j) = meanOf(F(:, j));  sd(j) = myMax(mySqrt(mySum((F(:, j) - mu(j)).^2) / (n - 1)), 1e-12);
end
Z = (F - mu) ./ sd;
w = zeros(nF, 1);  b = 0;  lr = 0.5;
for it = 1:3000
    p = 1 ./ (1 + myExp(-(Z * w + b)));
    w = w - lr * (Z' * (p - y) / n + lambda * w);
    b = b - lr * meanOf(p - y);
end
mdl = struct('w', w, 'b', b, 'mu', mu, 'sd', sd);
end

function p = predictLogReg(mdl, F)
p = 1 ./ (1 + myExp(-(((F - mdl.mu) ./ mdl.sd) * mdl.w + mdl.b)));
end

function plotXAI(X, FEAT, names, mdl, PIm, CF, acc, out, cr, cb)
% Fig 10: (a) permutation importance (mean and fold range), (b) the model's own
% standardised weights, (c, d) counterfactual explanations for two patches.
fig = figure('visible', 'off', 'position', [50 50 1500 560]);
K = size(PIm, 1);
pm = mySum(PIm, 1) / K;  order = descendingOrder(pm);  top = order(1:10);
axes('position', [0.09 0.11 0.17 0.76]); hold on;
for r = 1:10
    f = top(r);  yy = 11 - r;
    fill([0 pm(f) pm(f) 0], yy + [-0.35 -0.35 0.35 0.35], [0.12 0.44 0.55], 'edgecolor', 'none');
    plot([-maxOf(-PIm(:, f)') maxOf(PIm(:, f)')], [yy yy], 'k-', 'linewidth', 1.2);
end
set(gca, 'ytick', 1:10, 'yticklabel', names(top(10:-1:1)), 'fontsize', 8);  ylim([0.4 10.6]);
xlabel('Accuracy lost when shuffled');
title(sprintf('(a) Permutation importance\n(grouped CV, accuracy %.2f)', acc), 'fontsize', 9);
order = descendingOrder(myAbs(mdl.w'));  top = order(1:10);
axes('position', [0.36 0.11 0.17 0.76]); hold on;
for r = 1:10
    f = top(r);  yy = 11 - r;
    if mdl.w(f) > 0, c = cr; else, c = cb; end
    fill([0 mdl.w(f) mdl.w(f) 0], yy + [-0.35 -0.35 0.35 0.35], c, 'edgecolor', 'k');
end
plot([0 0], [0.4 10.6], 'k-');
set(gca, 'ytick', 1:10, 'yticklabel', names(top(10:-1:1)), 'fontsize', 8);  ylim([0.4 10.6]);
xlabel('Weight per SD (+ road, - building)');
title(sprintf('(b) White-box weights\n(logistic regression)'), 'fontsize', 9);
lab = {'Road', 'Building'};
for k = 1:2
    j = CF(k, 1);  f = CF(k, 2);
    axes('position', [0.56 + 0.22 * k - 0.22, 0.11, 0.2, 0.6]);  image(X(:, :, :, j));  axis image off;
    if k == 1, other = 'building'; else, other = 'road'; end
    title(sprintf('(%s) %s patch, P(road) = %.2f\nwould be called %s if\n%s went %.3g -> %.3g', ...
          char('b' + k), lab{k}, CF(k, 4), other, names{f}, FEAT(j, f), FEAT(j, f) + CF(k, 3)), ...
          'interpreter', 'none', 'fontsize', 9);
end
saveFig(fig, out, 'fig10_xai_explanations');
end

%% =====================================================================
%%            TASK 6: model comparison (hand-written classifiers)
%% =====================================================================
function best = tuneInner(kind, Z, y, fold, grid)
% Nested CV: each training fold is held out once, every grid value is scored on
% it, and the value with the highest mean inner accuracy wins (ties -> first value).
fs = uniqueInts(fold);
accs = zeros(numel(fs), numel(grid));
for a = 1:numel(fs)
    tr = fold ~= fs(a);  te = ~tr;
    if strcmp(kind, 'knn')
        S = knnScores(Z(tr, :), y(tr), Z(te, :), grid);
    else                                          % one deep tree, cut at each depth
        T = growTree(Z(tr, :), y(tr), myMax(grid), 5);
        S = zeros(mySum(te), numel(grid));
        for g = 1:numel(grid)
            S(:, g) = predictTree(T, Z(te, :), grid(g));
        end
    end
    accs(a, :) = mySum((S >= 0.5) == (y(te) == 1), 1) / mySum(te);
end
[~, i] = maxOf(mySum(accs, 1));             % first maximum wins a tie
best = grid(i);
end

function S = knnScores(Ztr, ytr, Zte, ks)
% k-NN: score = share of road patches among the k nearest training patches,
%   d(x, x_i)^2 = |x|^2 + |x_i|^2 - 2 x'x_i  (Euclidean, standardised features).
% The neighbour order does not depend on k, so all k in ks are scored at once.
D = mySum(Zte .^ 2, 2) + mySum(Ztr .^ 2, 2)' - 2 * Zte * Ztr';
% Partial selection sort: take the nearest remaining patch max(ks) times,
% for every test row at once, and mark it as used.
K = myMax(ks);  nT = size(D, 1);  Yn = zeros(nT, K);
for k = 1:K
    [~, j] = myMin(D, [], 2);
    Yn(:, k) = ytr(j);
    D((j - 1) * nT + (1:nT)') = inf;
end
C = myCumsum(Yn, 2);
S = C(:, ks) ./ ks;
end

function s = nbScore(Ztr, ytr, Zte)
% Gaussian naive Bayes:
%   log P(road|x) - log P(bld|x) = log(pi_1/pi_0) + sum_j [log N(x_j; mu_1j, v_1j) - log N(x_j; mu_0j, v_0j)]
% returned as the posterior P(road|x).
pr = meanOf(ytr);
L = myLog(pr) - myLog(1 - pr);
for c = [1 0]
    Zc = Ztr(ytr == c, :);
    nc = size(Zc, 1);  mu = mySum(Zc, 1) / nc;
    v = mySum((Zc - mu) .^ 2, 1) / (nc - 1) + 1e-6;   % sample variance; floor keeps v > 0
    ll = -0.5 * mySum(myLog(2 * PI() * v) + (Zte - mu) .^ 2 ./ v, 2);
    if c == 1, L = L + ll; else, L = L - ll; end
end
s = 1 ./ (1 + myExp(-L));
end

function s = ldaScore(Ztr, ytr, Zte)
% Fisher LDA with equal class covariance Sw:
%   score(x) = w'x - (mu_1 + mu_0)'w / 2 + log(pi_1/pi_0),  w = Sw^-1 (mu_1 - mu_0),
% road if score > 0. The colour means correlate at r ~ 1, so Sw is nearly singular;
% it is shrunk towards its diagonal: Sw = (1 - g) Sw + g diag(Sw), g = 0.1.
G = 0.1;
m1 = mySum(Ztr(ytr == 1, :), 1) / mySum(ytr == 1);  m0 = mySum(Ztr(ytr == 0, :), 1) / mySum(ytr == 0);
Rr = [Ztr(ytr == 1, :) - m1; Ztr(ytr == 0, :) - m0];
Sw = (Rr' * Rr) / (size(Ztr, 1) - 2);
Sw = (1 - G) * Sw + G * keepDiagonal(Sw);
w = mySolve(Sw, (m1 - m0)');
pr = meanOf(ytr);
s = Zte * w - 0.5 * (m1 + m0) * w + myLog(pr / (1 - pr));
end

function s = svmScore(Ztr, ytr, Zte)
% Linear SVM in the primal:  min  lambda/2 |w|^2 + mean( max(0, 1 - t_i (w'z_i + b)) ),
% t_i = +1 road / -1 building. Full-batch sub-gradient descent with step 0.5/sqrt(it);
% the average of the second half of the iterates is kept (it is more stable than the last).
LAM = 0.01;  t = 2 * ytr - 1;  n = size(Ztr, 1);
w = zeros(size(Ztr, 2), 1);  b = 0;  wa = w;  ba = 0;  na = 0;
for it = 1:2000
    act = t .* (Ztr * w + b) < 1;                 % points inside the margin
    gw = LAM * w - Ztr(act, :)' * t(act) / n;
    gb = -mySum(t(act)) / n;
    eta = 0.5 / mySqrt(it);
    w = w - eta * gw;  b = b - eta * gb;
    if it > 1000, wa = wa + w;  ba = ba + b;  na = na + 1; end
end
s = Zte * (wa / na) + ba / na;                    % road if s > 0
end

function T = growTree(Z, y, maxDepth, minLeaf)
% CART: every node takes the split (feature j, threshold t) that gives the lowest
% size-weighted Gini impurity  n_L G_L + n_R G_R,  G = 1 - p^2 - (1 - p)^2.
% Nodes are grown breadth-first; each stores its share of road patches.
% Each feature is sorted once (hand-written merge sort); a node keeps the
% sorted order by filtering it to its own rows, so no node sorts again.
n = numel(y);  O = zeros(n, size(Z, 2));
for j = 1:size(Z, 2)
    [~, O(:, j)] = mySortIdx(Z(:, j));
end
T = struct('feat', 0, 'thr', 0, 'left', 0, 'right', 0, 'frac', meanOf(y), 'depth', 0);
rows = {(1:n)'};
todo = 1;
while ~isempty(todo)
    nd = todo(1);  todo(1) = [];
    r = rows{nd};  yr = y(r);
    if T.depth(nd) >= maxDepth || numel(r) < 2 * minLeaf || myAll(yr == yr(1)), continue; end
    inNode = false(n, 1);  inNode(r) = true;
    [j, t] = bestSplit(Z, y, O, inNode, minLeaf);
    if j == 0, continue; end
    goL = Z(r, j) <= t;
    T.feat(nd) = j;  T.thr(nd) = t;
    for side = 1:2
        if side == 1, rr = r(goL); else, rr = r(~goL); end
        m = numel(T.feat) + 1;
        T.feat(m) = 0;  T.thr(m) = 0;  T.left(m) = 0;  T.right(m) = 0;
        T.frac(m) = meanOf(y(rr));  T.depth(m) = T.depth(nd) + 1;
        rows{m} = rr;  todo(end + 1) = m; %#ok<AGROW>
        if side == 1, T.left(nd) = m; else, T.right(nd) = m; end
    end
end
end

function [jBest, tBest] = bestSplit(Z, y, O, inNode, minLeaf)
% Try every feature; in sorted order the left-child counts for each cut are cumulative sums.
n = mySum(inNode);  nPos = mySum(y(inNode));  gBest = inf;  jBest = 0;  tBest = 0;
for j = 1:size(Z, 2)
    o = O(inNode(O(:, j)), j);                   % this node's rows, already sorted
    v = Z(o, j);  cl = myCumsum(y(o));
    i = (minLeaf:n - minLeaf)';
    i = i(v(i) < v(i + 1));                       % cut only between different values
    if isempty(i), continue; end
    pl = cl(i) ./ i;  pr = (nPos - cl(i)) ./ (n - i);
    g = i .* (1 - pl .^ 2 - (1 - pl) .^ 2) + (n - i) .* (1 - pr .^ 2 - (1 - pr) .^ 2);
    [gm, a] = myMin(g);
    if gm < gBest
        gBest = gm;  jBest = j;  tBest = (v(i(a)) + v(i(a) + 1)) / 2;
    end
end
end

function s = predictTree(T, Z, d)
% Follow the splits down to a leaf, or stop at depth d (so one deep tree can be
% evaluated at every smaller depth); the score is that node's share of road patches.
s = zeros(size(Z, 1), 1);
for i = 1:size(Z, 1)
    nd = 1;
    while T.feat(nd) > 0 && T.depth(nd) < d
        if Z(i, T.feat(nd)) <= T.thr(nd), nd = T.left(nd); else, nd = T.right(nd); end
    end
    s(i) = T.frac(nd);
end
end

function r = binaryMetrics(score, thr, y)
% [accuracy, Wilson CI low, CI high, precision, recall, specificity, F1, AUC]
yh = score >= thr;  yt = y == 1;
TP = mySum(yh & yt);  FP = mySum(yh & ~yt);  TN = mySum(~yh & ~yt);  FN = mySum(~yh & yt);
prec = TP / myMax(TP + FP, 1);  rec = TP / myMax(TP + FN, 1);  spec = TN / myMax(TN + FP, 1);
[lo, hi] = wilsonCI(TP + TN, numel(y));
[~, ~, auc] = rocCurve(score, y);
r = [(TP + TN) / numel(y), lo, hi, prec, rec, spec, 2 * prec * rec / myMax(prec + rec, EPS()), auc];
end

function lp = mcnemarExact(b, c)
% Exact McNemar test: under H0 the b + c patches that only one model gets right
% split 50/50, so p = 2 P(X <= min(b, c)), X ~ Bin(b + c, 0.5). Returns log10 p.
n = b + c;
if n == 0, lp = 0; return; end
lf = [0, myCumsum(myLog(1:n))];                     % lf(m + 1) = log(m!)
lt = zeros(1, myMin(b, c) + 1);
for i = 0:myMin(b, c)
    lt(i + 1) = lf(n + 1) - lf(i + 1) - lf(n - i + 1) - n * myLog(2);
end
m = myMax(lt);
lp = myMin(0, myLog10(2) + (m + myLog(mySum(myExp(lt - m)))) / myLog(10));
end

function s = forestScore(Ztr, ytr, Zte, nTree, mtry, seed)
% Random forest (Breiman, 2001): nTree CART trees, each grown to pure leaves on a
% bootstrap sample of the training patches, and each split chosen among only mtry
% randomly picked features. The score is the mean over trees of the leaf's share of
% road patches (with pure leaves this is the share of trees voting "road").
% A bootstrap sample is kept as counts w (how often each row was drawn), so every
% feature is sorted once per fold instead of once per tree.
n = numel(ytr);  O = zeros(n, size(Ztr, 2));
for j = 1:size(Ztr, 2)
    [~, O(:, j)] = mySortIdx(Ztr(:, j));
end
r = seed;  s = zeros(size(Zte, 1), 1);
for b = 1:nTree
    [u, r] = parkMiller(n, r);
    w = accumCounts(myFloor(u * n) + 1, n);        % n draws with replacement
    [T, r] = growRandomTree(Ztr, ytr, O, w, mtry, r);
    s = s + predictTree(T, Zte, inf);
end
s = s / nTree;
end

function [u, r] = parkMiller(k, r)
% k uniform numbers in [0, 1) from the Park-Miller "minimal standard" generator,
%   r_{i+1} = 16807 r_i mod (2^31 - 1)  (every product stays exact in double).
u = zeros(k, 1);
for i = 1:k
    r = myMod(16807 * r, 2147483647);
    u(i) = (r - 1) / 2147483646;
end
end

function w = accumCounts(idx, n)
% w(i) = how many times i appears in idx
w = zeros(n, 1);
for i = 1:numel(idx), w(idx(i)) = w(idx(i)) + 1; end
end

function [T, r] = growRandomTree(Z, y, O, w, mtry, r)
% CART grown until every leaf is pure, on rows weighted by their bootstrap counts w.
% Each node draws mtry of the features without replacement (partial Fisher-Yates).
n = numel(y);  p = size(Z, 2);
T = struct('feat', 0, 'thr', 0, 'left', 0, 'right', 0, ...
           'frac', mySum(w .* y) / mySum(w), 'depth', 0);
rows = {myFind(w > 0)};  todo = 1;
while ~isempty(todo)
    nd = todo(1);  todo(1) = [];
    rr = rows{nd};
    if myAll(y(rr) == y(rr(1))), continue; end       % pure node: leaf
    inNode = false(n, 1);  inNode(rr) = true;
    [u, r] = parkMiller(mtry, r);
    f = 1:p;
    for i = 1:mtry                               % pick mtry features
        k = i + myFloor(u(i) * (p - i + 1));
        t = f(i);  f(i) = f(k);  f(k) = t;
    end
    [j, thr] = bestSplitWeighted(Z, y, O, w, inNode, f(1:mtry));
    if j == 0, continue; end                     % no usable cut: leaf
    goL = Z(rr, j) <= thr;
    T.feat(nd) = j;  T.thr(nd) = thr;
    for side = 1:2
        if side == 1, ch = rr(goL); else, ch = rr(~goL); end
        m = numel(T.feat) + 1;
        T.feat(m) = 0;  T.thr(m) = 0;  T.left(m) = 0;  T.right(m) = 0;
        T.frac(m) = mySum(w(ch) .* y(ch)) / mySum(w(ch));  T.depth(m) = T.depth(nd) + 1;
        rows{m} = ch;  todo(end + 1) = m; %#ok<AGROW>
        if side == 1, T.left(nd) = m; else, T.right(nd) = m; end
    end
end
end

function [jBest, tBest] = bestSplitWeighted(Z, y, O, w, inNode, feats)
% Lowest weighted Gini  W_L G_L + W_R G_R  over the given features; W = summed counts.
W = mySum(w(inNode));  P = mySum(w(inNode) .* y(inNode));
gBest = inf;  jBest = 0;  tBest = 0;
for j = feats
    o = O(inNode(O(:, j)), j);                   % node rows, already sorted by feature j
    v = Z(o, j);  wl = myCumsum(w(o));  cl = myCumsum(w(o) .* y(o));
    i = myFind(v(1:end - 1) < v(2:end));           % cut only between different values
    if isempty(i), continue; end
    nl = wl(i);  nr = W - nl;  pl = cl(i) ./ nl;  pr = (P - cl(i)) ./ nr;
    g = nl .* (1 - pl .^ 2 - (1 - pl) .^ 2) + nr .* (1 - pr .^ 2 - (1 - pr) .^ 2);
    [gm, a] = myMin(g);
    if gm < gBest
        gBest = gm;  jBest = j;  tBest = (v(i(a)) + v(i(a) + 1)) / 2;
    end
end
end

function s = rbfSvmScore(Ztr, ytr, Zte)
% RBF-kernel SVM, f(x) = sum_i beta_i k(x_i, x) + b,  k(x, x') = exp(-|x - x'|^2 / (2 sig^2)).
% Minimises  lambda/2 |f|^2 + mean(max(0, 1 - t_i f(x_i)))  by sub-gradient descent in
% function space (kernel Pegasos, full batch): beta <- (1 - eta lambda) beta + eta/n t_act.
% sig = median distance between training patches (median heuristic); lambda = 1/n (C = 1).
% As in svmScore, the second half of the iterates is averaged.
n = size(Ztr, 1);  t = 2 * ytr - 1;  LAM = 1 / n;
sq = mySum(Ztr .^ 2, 2);
D2 = myMax(sq + sq' - 2 * (Ztr * Ztr'), 0);
sub = 1:4:n;                                     % median over an evenly spaced subset
Ds = mySqrt(D2(sub, sub));  Ds = Ds(upperMask(numel(sub)));
sig = quantileOf(mySort(Ds), 0.5);
K = myExp(-D2 / (2 * sig ^ 2));
beta = zeros(n, 1);  b = 0;  ba = beta;  bb = 0;  na = 0;
for it = 1:3000
    act = t .* (K * beta + b) < 1;
    eta = 1 / (LAM * it);                        % Pegasos step
    beta = (1 - eta * LAM) * beta + eta / n * (t .* act);
    b = b + 0.5 / mySqrt(it) * mySum(t(act)) / n;
    if it > 1500, ba = ba + beta;  bb = bb + b;  na = na + 1; end
end
sq2 = mySum(Zte .^ 2, 2);
Kte = myExp(-myMax(sq2 + sq' - 2 * (Zte * Ztr'), 0) / (2 * sig ^ 2));
s = Kte * (ba / na) + bb / na;                   % road if s > 0
end

function plotModels(names, R, SC, y, out)
% Fig 13: (a) accuracy with its 95 % Wilson CI and the AUC for each model,
% (b) the out-of-fold ROC curves of all eight models on one set of axes.
fig = figure('visible', 'off', 'position', [50 50 1450 540]);
nM = numel(names);
cols = [0.12 0.44 0.55; 0.85 0.37 0.01; 0.46 0.44 0.70; 0.11 0.62 0.47; 0.90 0.67 0.00; 0.65 0.46 0.11; ...
        0.91 0.16 0.54; 0.40 0.40 0.40];
axes('position', [0.17 0.12 0.33 0.76]);  hold on;
for m = 1:nM
    yy = nM + 1 - m;
    fill([0.5 R(m, 1) R(m, 1) 0.5], yy + [-0.3 -0.3 0.3 0.3], cols(m, :), 'edgecolor', 'none');
    plot([R(m, 2) R(m, 3)], [yy yy], 'k-', 'linewidth', 1.5);
    plot(R(m, 8), yy, 'kd', 'markerfacecolor', 'w', 'markersize', 7);
    text(0.51, yy, sprintf('%.3f', R(m, 1)), 'color', 'w', 'fontsize', 8, 'fontweight', 'bold');
end
set(gca, 'ytick', 1:nM, 'yticklabel', names(nM:-1:1), 'fontsize', 9);
xlim([0.5 1]);  ylim([0.4 nM + 0.6]);  box on;
xlabel('Accuracy (bar, line = 95% CI) and AUC (diamond)');
title('(a) Eight classifiers on the same grouped 5-fold CV', 'fontsize', 10);
axes('position', [0.6 0.12 0.36 0.76]);  hold on;
lab = cell(1, nM);
for m = 1:nM
    [fp, tp, a] = rocCurve(SC(:, m), y);
    plot(fp, tp, '-', 'color', cols(m, :), 'linewidth', 1.6);
    lab{m} = sprintf('%s (AUC %.3f)', names{m}, a);
end
plot([0 1], [0 1], 'k:');
legend(lab, 'location', 'southeast', 'fontsize', 8);
axis([0 1 0 1]);  axis square;  box on;
xlabel('False positive rate');  ylabel('True positive rate');
title('(b) Out-of-fold ROC curves', 'fontsize', 10);
saveFig(fig, out, 'fig13_model_comparison');
end

%% =====================================================================
%%   Basic maths, hand-written (no MATLAB maths functions are called)
%% =====================================================================
% Only the language itself is used here: + - * / .^ (integer powers), comparisons,
% indexing, loops, and the array tools size, numel, zeros, ones, reshape, permute.
% The reductions work along one dimension at a time and are vectorised over the
% others, so they stay fast on whole images and feature matrices.

function v = PI()
v = 3.141592653589793;
end

function v = EPS()
v = 2.220446049250313e-16;           % spacing of doubles near 1
end

function d = firstDim(x)
% First dimension longer than 1, as MATLAB's own reductions choose it.
sz = size(x);  d = 1;
while d < numel(sz) && sz(d) == 1, d = d + 1; end
end

function [A, sz, order] = toColumns(x, dim)
% Puts dimension dim first and folds the others into columns.
sz = size(x);
if dim > numel(sz), sz(end + 1:dim) = 1; end
order = [dim, 1:dim - 1, dim + 1:numel(sz)];
cols = 1;
for k = order(2:end), cols = cols * sz(k); end
A = reshape(permute(double(x), order), sz(dim), cols);
end

function y = fromColumns(A, sz, order)
% Undoes toColumns for a result that now has one row.
out = sz(order);  out(1) = 1;
back = zeros(1, numel(order));
back(order) = 1:numel(order);
y = permute(reshape(A, out), back);
end

function s = mySum(x, dim)
% Sum along dim, as a row of ones times the matrix: [1 1 ... 1] * A adds up
% every column of A in one matrix product.
if nargin < 2
    if numel(x) == 0, s = 0; return; end
    if size(x, 1) == 1, dim = 2; else, dim = 1; end
    if numel(size(x)) > 2, dim = firstDim(x); end
end
if numel(size(x)) == 2 && dim == 1
    s = ones(1, size(x, 1)) * double(x);  return
end
if numel(size(x)) == 2 && dim == 2
    s = double(x) * ones(size(x, 2), 1);  return
end
[A, sz, order] = toColumns(x, dim);
s = fromColumns(ones(1, size(A, 1)) * A, sz, order);
end

function c = myCumsum(x, dim)
% Running sum along dim: after the step with shift d every entry holds the sum
% of the 2d entries up to it (log2(n) vectorised steps).
if nargin < 2, dim = firstDim(x); end
if numel(size(x)) == 2 && (dim == 1 || size(x, 1) == 1)
    flip = dim == 2;                     % rows are summed as columns
    if flip, A = double(x)'; else, A = double(x); end
    n = size(A, 1);  d = 1;
    while d < n
        A(d + 1:n, :) = A(d + 1:n, :) + A(1:n - d, :);
        d = 2 * d;
    end
    if flip, c = A'; else, c = A; end
    return
end
[A, sz, order] = toColumns(x, dim);
n = size(A, 1);  d = 1;
while d < n
    A(d + 1:n, :) = A(d + 1:n, :) + A(1:n - d, :);
    d = 2 * d;
end
back = zeros(1, numel(order));
back(order) = 1:numel(order);
c = permute(reshape(A, sz(order)), back);
end

function [m, idx] = myMax(a, b, dim)
% myMax(x): largest value (and its first position) along the first long dimension.
% myMax(a, b): the larger of a and b, element by element.  myMax(x, [], dim).
if nargin == 2, m = pickLarger(a, b, true); return; end
if nargin < 3, dim = firstDim(a); end
[m, idx] = extremeAlong(a, dim, true);
end

function [m, idx] = myMin(a, b, dim)
% Same as myMax, for the smallest value.
if nargin == 2, m = pickLarger(a, b, false); return; end
if nargin < 3, dim = firstDim(a); end
[m, idx] = extremeAlong(a, dim, false);
end

function m = pickLarger(a, b, wantMax)
% Element-wise max or min of a and b (scalars expand); a NaN loses to a number.
% Adding zeros of the other's size expands a scalar without touching Inf.
m = double(a) + zeros(size(b));
other = double(b) + zeros(size(a));
if wantMax, take = other > m; else, take = other < m; end
take = take | (m ~= m);
m(take) = other(take);
end

function [m, idx] = extremeAlong(x, dim, wantMax)
% Knock-out rounds: rows 1-2, 3-4, ... are compared and the winner moves on.
% Ties keep the earlier row, so idx is the first position, as in MATLAB.
[A, sz, order] = toColumns(x, dim);
n = size(A, 1);
I = (1:n)' * ones(1, size(A, 2));
A(A ~= A) = -inf * (2 * wantMax - 1);      % NaN never wins
while size(A, 1) > 1
    if numel(1:2:size(A, 1)) * 2 > size(A, 1)
        A(end + 1, :) = -inf * (2 * wantMax - 1);  I(end + 1, :) = 0;
    end
    a = A(1:2:end, :);  b = A(2:2:end, :);
    ia = I(1:2:end, :);  ib = I(2:2:end, :);
    if wantMax, take = b > a; else, take = b < a; end
    a(take) = b(take);  ia(take) = ib(take);
    A = a;  I = ia;
end
m = fromColumns(A, sz, order);
idx = fromColumns(I, sz, order);
end

function tf = myAll(x)
tf = mySum(~x(:)) == 0;
end

function y = myAbs(x)
y = x;  neg = y < 0;  y(neg) = -y(neg);
end

function r = myFloor(x)
% Adding and then removing 2^52 rounds a double to the nearest whole number
% (the fraction bits fall off the end); one step down fixes the round-ups.
C = 4503599627370496;                % 2^52: from here on every double is whole
x = double(x);  r = x;
small = myAbs(x) < C;                % also false for Inf and NaN
pos = small & x >= 0;  neg = small & x < 0;
r(pos) = (x(pos) + C) - C;
r(neg) = (x(neg) - C) + C;
up = r > x;
r(up) = r(up) - 1;
end

function m = myMod(a, b)
% a - floor(a/b) * b, the sign of b, as MATLAB's mod
m = a - myFloor(a ./ b) .* b;
zero = (b + zeros(size(a))) == 0;
m(zero) = a(zero);
end

function idx = myFind(c, k)
% Positions of the non-zero entries (a row for a row input, else a column);
% myFind(c, k) keeps the first k.
lin = 1:numel(c);
lin = lin(c(:)' ~= 0);
if nargin > 1 && numel(lin) > k, lin = lin(1:k); end
if size(c, 1) ~= 1, lin = lin'; end
idx = lin;
end

function [r, cc] = myFind2(B)
% Row and column of every non-zero entry, column by column.
lin = myFind(B(:));
r = myMod(lin - 1, size(B, 1)) + 1;
cc = (lin - r) / size(B, 1) + 1;
end

function y = mySqrt(x)
% Square root by Newton's method, y <- (y + x/y)/2, after scaling x by powers
% of 4 into [1/4, 4] so that six steps reach full double precision.
x = double(x);  y = zeros(size(x));
pos = x > 0 & x < inf;
m = x(pos);  s = ones(size(m));
for f = [2^128, 2^32, 2^8, 4]
    while ~isempty(m(m > f))
        b = m > f;  m(b) = m(b) / f;  s(b) = s(b) * mySqrtPow2(f);
    end
    while ~isempty(m(m < 1 / f))
        b = m < 1 / f;  m(b) = m(b) * f;  s(b) = s(b) / mySqrtPow2(f);
    end
end
r = (1 + m) / 2;
for it = 1:6, r = (r + m ./ r) / 2; end
y(pos) = r .* s;
y(x == inf) = inf;
y(x < 0 | x ~= x) = NaN;
end

function r = mySqrtPow2(f)
% Square root of an even power of two: 2^128 -> 2^64, ..., 4 -> 2.
r = 1;
while r * r < f, r = r * 2; end
end

function y = myExp(x)
% e^x = 2^k e^r with k the nearest whole number to x / ln 2 and |r| <= ln(2)/2;
% e^r from its Taylor series 1 + r + r^2/2! + ... (20 terms). ln 2 is split into
% a short head (exact when multiplied by k) and a tail, so r keeps every digit.
LN2 = 0.6931471805599453;  LN2_HEAD = 0.6931471803691238;  LN2_TAIL = 1.9082149292705877e-10;
x = double(x);
k = myFloor(x / LN2 + 0.5);
r = (x - k * LN2_HEAD) - k * LN2_TAIL;
term = ones(size(x));  y = term;
for n = 1:20
    term = term .* r / n;
    y = y + term;
end
y = y .* 2 .^ k;
y(x == inf) = inf;  y(x == -inf) = 0;  y(x ~= x) = NaN;
end

function y = myLog(x)
% ln x = e ln 2 + ln m, where x = m 2^e and m is near 1. For ln m the series
% ln m = 2 (z + z^3/3 + z^5/5 + ...), z = (m - 1)/(m + 1), |z| < 0.18 (20 terms).
LN2 = 0.6931471805599453;  SQRT2 = 1.4142135623730951;
x = double(x);  y = zeros(size(x));
pos = x > 0 & x < inf;
m = x(pos);  e = zeros(size(m));
for k = [64, 16, 4, 1]
    f = 2 ^ k;
    while ~isempty(m(m >= f))
        b = m >= f;  m(b) = m(b) / f;  e(b) = e(b) + k;
    end
    while ~isempty(m(m < 1 / f))
        b = m < 1 / f;  m(b) = m(b) * f;  e(b) = e(b) - k;
    end
end
b = m < 1;    m(b) = m(b) * 2;  e(b) = e(b) - 1;   % now 1 <= m < 2
b = m > SQRT2; m(b) = m(b) / 2;  e(b) = e(b) + 1;  % now 0.71 < m <= 1.41
z = (m - 1) ./ (m + 1);  z2 = z .* z;
t = z;  s = z;
for n = 3:2:41
    t = t .* z2;
    s = s + t / n;
end
y(pos) = e * LN2 + 2 * s;
y(x == 0) = -inf;  y(x == inf) = inf;
y(x < 0 | x ~= x) = NaN;
end

function y = myLog10(x)
y = myLog(x) / 2.302585092994046;    % ln 10
end

function a = myAtan2(y, x)
% Angle of the point (x, y) in (-pi, pi]. atan(t) for 0 <= t <= 1 comes from its
% series after halving the angle twice, t <- t / (1 + sqrt(1 + t^2)); the octant
% is then restored from the signs and the sizes of x and y.
y = double(y) + zeros(size(x));  x = double(x) + zeros(size(y));
ax = myAbs(x);  ay = myAbs(y);
big = myMax(ax, ay);  small = myMin(ax, ay);
t = zeros(size(x));
nz = big > 0;
t(nz) = small(nz) ./ big(nz);
for h = 1:2, t = t ./ (1 + mySqrt(1 + t .* t)); end
t2 = t .* t;  term = t;  s = t;
for n = 3:2:41
    term = -term .* t2;
    s = s + term / n;
end
a = 4 * s;
a(ay > ax) = PI() / 2 - a(ay > ax);
a(x < 0) = PI() - a(x < 0);
a(y < 0) = -a(y < 0);
end

function [s, c] = mySinCos(th)
% Sine and cosine from their Taylor series, after moving th into [-pi, pi].
th = double(th);
r = th - 2 * PI() * myFloor(th / (2 * PI()) + 0.5);
r2 = r .* r;
s = r;  c = ones(size(r));
ts = r;  tc = ones(size(r));
for n = 1:15
    ts = -ts .* r2 / ((2 * n) * (2 * n + 1));
    tc = -tc .* r2 / ((2 * n - 1) * (2 * n));
    s = s + ts;  c = c + tc;
end
end

function v = myNorm(x)
v = mySqrt(mySum(x(:) .^ 2));
end

function x = mySolve(A, b)
% Solves A x = b by Gaussian elimination with partial pivoting.
n = size(A, 1);  M = [double(A), double(b)];
for k = 1:n
    [~, p] = myMax(myAbs(M(k:n, k)));
    p = p + k - 1;
    M([k p], :) = M([p k], :);
    for i = k + 1:n
        M(i, :) = M(i, :) - M(i, k) / M(k, k) * M(k, :);
    end
end
x = zeros(n, size(b, 2));
for k = n:-1:1
    x(k, :) = (M(k, n + 1:end) - M(k, k + 1:n) * x(k + 1:n, :)) / M(k, k);
end
end

function v = myLinspace(a, b, n)
v = a + (0:n - 1) * (b - a) / (n - 1);
v(end) = b;
end

function [X, Y] = myMeshgrid(u, v)
% X repeats the row u for every entry of v; Y repeats the column v.
X = ones(numel(v), 1) * u(:)';
Y = v(:) * ones(1, numel(u));
end

function B = myRepmat(A, r, c)
B = A(myMod(0:r * size(A, 1) - 1, size(A, 1)) + 1, ...
      myMod(0:c * size(A, 2) - 1, size(A, 2)) + 1);
end

function I = myEye(n)
I = zeros(n);  I(1:n + 1:end) = 1;
end

function D = keepDiagonal(A)
% A with everything off the main diagonal set to zero
n = size(A, 1);  D = zeros(n);  D(1:n + 1:end) = A(1:n + 1:end);
end

function U = upperMask(n)
% true above the main diagonal of an n x n matrix
U = (1:n)' < (1:n);
end
