function ADS_final_map3(roeFile, oakFile, featFile, jobs, outDir)
%ADS_FINAL_MAP3  Map whole 1 km tiles as other / road / roof with two hand-coded RBF-kernel SVMs.
% Stage A separates built-up patches (road or roof) from "other" patches. Stage B separates road
% from roof. A window that stage A rejects is "other"; stage B names the rest.
% Both stages train on Roehampton only. Old Oak Common is used only for testing.
% OSM construction areas count as "other" here.
%
% INPUTS
%   roeFile, oakFile  patch files for Roehampton and Old Oak (X = images, y = class 0..3)
%   featFile          features.mat from ADS_final_train (Fr, yr = Roehampton; Fo, yo = Old Oak)
%   jobs              n x 3 cell array, one row per tile: {tile folder, mask folder, tile name}
%   outDir            folder for the results
% OUTPUTS (files in outDir)
%   confusion_oldoak_patches.csv  3 x 3 confusion matrix on the Old Oak patches
%   map3_results.csv              accuracy, recalls, road precision and IoU for each tile
%   <tile>_map3.png               aerial photo | predicted map | OSM mask
%   window_features.mat           saved features, so a rerun skips the slow step
% No toolbox or statistics functions are used; see the policy in ADS_midterm.m.

%% Settings
% THR is the share of a window one class must cover before the window is scored (classes 0..3).
% It matches the rule used to cut the training patches.
W = 64;  STEP = 32;  THR = [0.85 0.40 0.70 0.50];
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>

%% Training and test features
F = load(featFile);  Fr = F.Fr;  yr = F.yr;  Fo = F.Fo;  yo = F.yo;
Fro = otherFeatures(roeFile);  Foo = otherFeatures(oakFile);
fprintf('other patches: Roehampton %d, Old Oak %d\n', size(Fro, 1), size(Foo, 1));

%% Features of every sliding window
nJ = size(jobs, 1);
wf = fullfile(outDir, 'window_features.mat');
Fw = cell(nJ, 1);  nr = zeros(nJ, 1);  nc = zeros(nJ, 1);
if exist(wf, 'file')
    L = load(wf);  Fw = L.Fw;  nr = L.nr;  nc = L.nc;
    fprintf('window features loaded from %s\n', wf);
end
for j = 1:nJ
    if ~isempty(Fw{j}), continue; end
    I = imread(fullfile(jobs{j, 1}, [jobs{j, 3} '.jpg']));
    nr(j) = myFloor((size(I, 1) - W) / STEP) + 1;
    nc(j) = myFloor((size(I, 2) - W) / STEP) + 1;
    ncj = nc(j);  nW = nr(j) * nc(j);
    Fj = zeros(nW, 34);
    parfor k = 1:nW
        r = myFloor((k - 1) / ncj);  c = k - 1 - r * ncj;
        Fj(k, :) = extractFeatures(I(r*STEP+1:r*STEP+W, c*STEP+1:c*STEP+W, :));
    end
    Fw{j} = Fj;
    fprintf('%s: %d windows featured\n', jobs{j, 3}, nW);
end
Fall = cat(1, Fw{:});
if ~exist(wf, 'file'), save(wf, 'Fw', 'nr', 'nc', 'jobs', '-v7.3'); end

%% Two-stage classification
% Row order of Fte: Old Oak road/roof patches, Old Oak other patches, then all windows.
Fte = [Fo; Foo; Fall];
FtrA = [Fr; Fro];  ytrA = [ones(size(Fr, 1), 1); zeros(size(Fro, 1), 1)];
[ZA, ZteA] = standardiseTrainTest(FtrA, Fte);
sA = rbfSvmChunked(ZA, ytrA, ZteA, 4000);         % built-up if > 0
fprintf('stage A done\n');
[ZB, ZteB] = standardiseTrainTest(Fr, Fte);
sB = rbfSvmChunked(ZB, yr, ZteB, 4000);           % road if > 0
fprintf('stage B done\n');
pc = zeros(size(Fte, 1), 1);                      % 0 other, 1 road, 2 roof
built = sA > 0;
pc(built & sB > 0) = 1;  pc(built & sB <= 0) = 2;

%% Test on the Old Oak patches
NAMES = {'other', 'road', 'roof'};
nO = numel(yo);  nOO = size(Foo, 1);
tru = [2 - double(yo == 1); zeros(nOO, 1)];       % road -> 1, roof -> 2, other -> 0
prd = pc(1:nO + nOO);
C = confusion(tru, prd);
reportConfusion(C, NAMES, 'Old Oak patches');
fid = fopen(fullfile(outDir, 'confusion_oldoak_patches.csv'), 'w');
fprintf(fid, 'true_class,pred_other,pred_road,pred_roof\n');
for i = 1:3, fprintf(fid, '%s,%d,%d,%d\n', NAMES{i}, C(i, 1), C(i, 2), C(i, 3)); end
fclose(fid);

%% Maps and scores for each tile
fid = fopen(fullfile(outDir, 'map3_results.csv'), 'w');
fprintf(fid, 'tile,scored,accuracy,recall_other,recall_road,recall_roof,road_precision,iou_road,iou_roof\n');
off = nO + nOO;
for j = 1:nJ
    n1 = nr(j);  n2 = nc(j);
    pj = pc(off + 1:off + n1 * n2);  off = off + n1 * n2;
    G = reshape(pj, n2, n1)';                     % class of the window at each grid position
    I = imread(fullfile(jobs{j, 1}, [jobs{j, 3} '.jpg']));
    M = imread(fullfile(jobs{j, 2}, [jobs{j, 3} '_mask.png']));
    lab = -ones(n1, n2);
    for r = 1:n1
        for c = 1:n2
            blk = M((r-1)*STEP+1:(r-1)*STEP+W, (c-1)*STEP+1:(c-1)*STEP+W);
            best = 0;  bk = 0;
            for k = 0:3
                fr = mySum(blk(:) == k) / (W * W);
                if fr > best, best = fr;  bk = k; end
            end
            if best >= THR(bk + 1), lab(r, c) = bk; end
        end
    end
    lab(lab == 3) = 0;
    ev = lab >= 0;
    Cj = confusion(lab(ev), G(ev));
    nE = mySum(Cj(:));  acc = (Cj(1, 1) + Cj(2, 2) + Cj(3, 3)) / nE;
    rc = [Cj(1, 1) / mySum(Cj(1, :)), Cj(2, 2) / mySum(Cj(2, :)), Cj(3, 3) / mySum(Cj(3, :))];
    pp = Cj(2, 2) / mySum(Cj(:, 2));
    reportConfusion(Cj, NAMES, [jobs{j, 3} ' windows']);
    % Draw at 1/4 size. Each window paints only its 32 x 32 centre (offset 16 px), so the painted
    % squares tile the image without overlapping.
    O = myFloor(myMin(size(I, 1), size(I, 2)) / 4);
    q = 4 * (1:O);
    A = I(q, q, :);
    ri = myMin(myMax(myFloor((q - 17) / STEP) + 1, 1), n1);
    ci = myMin(myMax(myFloor((q - 17) / STEP) + 1, 1), n2);
    Gp = G(ri, ci);
    cr = [0.93 0.20 0.15];  cb = [0.10 0.35 0.85];
    a = 0.45 * double(Gp > 0);
    Ap = zeros(O, O, 3);
    for ch = 1:3
        Bp = (Gp == 1) * cr(ch) + (Gp == 2) * cb(ch);
        Ap(:, :, ch) = (1 - a) .* double(A(:, :, ch)) + a .* 255 .* Bp;
    end
    Ap = uint8(Ap);
    Mq = M(q, q);
    % IoU uses every drawn pixel, including the mixed windows left out of the scores above.
    iou = [0 0];
    for k = 1:2
        iou(k) = mySum(Gp(:) == k & Mq(:) == k) / mySum(Gp(:) == k | Mq(:) == k);
    end
    fprintf(fid, '%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', jobs{j, 3}, nE, acc, ...
            rc(1), rc(2), rc(3), pp, iou(1), iou(2));
    fprintf('IoU road %.3f, roof %.3f\n', iou(1), iou(2));
    COL = [0.55 0.55 0.55; 0.93 0.20 0.15; 0.10 0.35 0.85; 0.95 0.65 0.10];
    Am = zeros(O, O, 3);
    for ch = 1:3
        T = zeros(O, O);
        for k = 0:3, T(Mq == k) = COL(k + 1, ch); end
        Am(:, :, ch) = 0.55 * double(A(:, :, ch)) + 0.45 * 255 * T;
    end
    imwrite([A, Ap, uint8(Am)], fullfile(outDir, [jobs{j, 3} '_map3.png']));
end
fclose(fid);
end

function F = otherFeatures(file)
% 34 features for every other (0) and construction (3) patch in the file; one row per patch
S = load(file);
keep = S.y == 0 | S.y == 3;
X = S.X(:, :, :, keep);
n = size(X, 4);  F = zeros(n, 34);
parfor i = 1:n
    F(i, :) = extractFeatures(X(:, :, :, i));
end
end

function s = rbfSvmChunked(Ztr, ytr, Zte, chunk)
% Scores s for the rows of Zte from an RBF-kernel SVM trained on Ztr with labels ytr (1 or 0).
% Training matches rbfSvmScore in ADS_midterm.m: kernel Pegasos on the full batch, sigma from the
% median pairwise distance, and the second half of the iterates averaged.
% Test rows are scored `chunk` at a time because 48,000 windows against 7,500 training rows
% would need a kernel matrix too big for memory.
n = size(Ztr, 1);  t = 2 * ytr - 1;  LAM = 1 / n;
sq = mySum(Ztr .^ 2, 2);
D2 = myMax(sq + sq' - 2 * (Ztr * Ztr'), 0);
sub = 1:4:n;
Ds = mySqrt(D2(sub, sub));  Ds = Ds(upperMask(numel(sub)));
sig = quantileOf(mySort(Ds), 0.5);
K = myExp(-D2 / (2 * sig ^ 2));
clear D2;
beta = zeros(n, 1);  b = 0;  ba = beta;  bb = 0;  na = 0;
for it = 1:3000
    act = t .* (K * beta + b) < 1;
    eta = 1 / (LAM * it);
    beta = (1 - eta * LAM) * beta + eta / n * (t .* act);
    b = b + 0.5 / mySqrt(it) * mySum(t(act)) / n;
    if it > 1500, ba = ba + beta;  bb = bb + b;  na = na + 1; end
end
clear K;
w = ba / na;  b0 = bb / na;
m = size(Zte, 1);  s = zeros(m, 1);
for a = 1:chunk:m
    z = a:myMin(a + chunk - 1, m);
    sq2 = mySum(Zte(z, :) .^ 2, 2);
    Kte = myExp(-myMax(sq2 + sq' - 2 * (Zte(z, :) * Ztr'), 0) / (2 * sig ^ 2));
    s(z) = Kte * w + b0;
end
end

function C = confusion(t, p)
% C(i, j) = count of items with true class i-1 predicted as class j-1 (classes 0, 1, 2)
C = zeros(3, 3);
for i = 0:2
    for j = 0:2
        C(i + 1, j + 1) = mySum(t(:) == i & p(:) == j);
    end
end
end

function reportConfusion(C, names, label)
% print a 3 x 3 confusion matrix with the recall of each class
nE = mySum(C(:));
fprintf('\n%s (%d items), accuracy %.3f\n          pred other  pred road  pred roof   recall\n', ...
        label, nE, (C(1, 1) + C(2, 2) + C(3, 3)) / nE);
for i = 1:3
    fprintf('%-8s %10d %10d %10d    %.3f\n', names{i}, C(i, 1), C(i, 2), C(i, 3), C(i, i) / mySum(C(i, :)));
end
end

%% =====================================================================
% Hand-written helpers copied from ADS_midterm.m (features, standardising, RBF SVM, maths)
%% =====================================================================

