function ADS_final_map6(roeFile, imgRoot, maskDir, outDir)
%ADS_FINAL_MAP6  Wider view, balanced training and a one-model option for other / road / roof.
% Eight setups: Roehampton with or without Old Oak training tiles, 34 features (one 16 m square)
% or 68 (adds the 48 m area around it), two-stage SVM or three one-against-rest SVMs.
% The setup with the best mean recall on TUNE is scored once on FINAL, next to the plain setup.
% TRAIN windows within GAP pixels of any other tile group's shared edge are left out.
TRAIN = {'tq2181', 'tq2182', 'tq2183'};  TUNE = {'tq2082'};  FINAL = {'tq2081', 'tq2083'};
SUF = '_rgb_250_08';  SEED = 2026;  GAP = 256;
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>
ff = fullfile(outDir, 'features.mat');
if exist(ff, 'file')
    L = load(ff);  D = L.D;
else
    S = load(roeFile);  n = numel(S.y);  D.Fr = zeros(n, 68);
    D.yr = mod3(S.y(:));
    for t = 1:numel(S.tileNames)
        k = find(S.tile == t);
        if isempty(k), continue; end
        D.Fr(k, :) = featurise(findTile(imgRoot, S.tileNames{t}), S.row(k), S.col(k));
    end
    fprintf('Roehampton featured\n');
    [D.Ft, D.yt] = tileSet(TRAIN, SUF, imgRoot, maskDir, GAP);
    [D.Fv, D.yv] = tileSet(TUNE, SUF, imgRoot, maskDir, 0);
    [D.Fe, D.ye] = tileSet(FINAL, SUF, imgRoot, maskDir, 0);
    save(ff, 'D');
end
ir = balanced(D.yr, SEED);  it = balanced(D.yt, SEED + 1);
TR = {D.Fr(ir, :), D.yr(ir); [D.Fr(ir, :); D.Ft(it, :)], [D.yr(ir); D.yt(it)]};
src = {'Roe', 'Roe+OO'};  nf = [34 68];  meth = {'2stage', '1vsRest'};
fprintf('rows per class: Roe %d, Old Oak %d; tune %d, final %d windows\n', numel(ir) / 3, numel(it) / 3, numel(D.yv), numel(D.ye));
fid = fopen(fullfile(outDir, 'map6_results.csv'), 'w');
fprintf(fid, 'set,train,features,method,accuracy,recall_other,recall_road,recall_roof,mean_recall,road_precision,road_f1\n');
best = -1;  pick = [1 1 1];
for a = 1:2
    for b = 1:2
        for m = 1:2
            p = predict3(TR{a, 1}(:, 1:nf(b)), TR{a, 2}, D.Fv(:, 1:nf(b)), m);
            mr = score(fid, 'TUNE', src{a}, nf(b), meth{m}, D.yv, p);
            if mr > best, best = mr;  pick = [a b m]; end
        end
    end
end
cfg = [1 1 1; pick];
for q = 1:2
    a = cfg(q, 1);  b = cfg(q, 2);  m = cfg(q, 3);
    p = predict3(TR{a, 1}(:, 1:nf(b)), TR{a, 2}, D.Fe(:, 1:nf(b)), m);
    score(fid, 'FINAL', src{a}, nf(b), meth{m}, D.ye, p);
end
fclose(fid);
end

function y = mod3(y)
% construction (3) counts as other (0)
y = double(y);  y(y == 3) = 0;
end

function idx = balanced(y, seed)
% The same number of rows from each class, picked with the seeded shuffle
n = myMin(myMin(mySum(y == 0), mySum(y == 1)), mySum(y == 2));
idx = zeros(3 * n, 1);
for c = 0:2
    k = find(y == c);  p = lcgShuffle(numel(k), seed + c);
    idx(c * n + 1:(c + 1) * n) = k(p(1:n));
end
end

function p = predict3(F, y, Fe, m)
% Class 0, 1 or 2 for every row of Fe
[Z, Ze] = standardiseTrainTest(F, Fe);
if m == 1
    sA = rbfSvmChunked(Z, double(y > 0), Ze, 2000);
    b = y > 0;  [Z, Ze] = standardiseTrainTest(F(b, :), Fe);
    sB = rbfSvmChunked(Z, double(y(b) == 1), Ze, 2000);
    p = zeros(size(Fe, 1), 1);  p(sA > 0 & sB > 0) = 1;  p(sA > 0 & sB <= 0) = 2;
else
    s = zeros(size(Fe, 1), 3);
    for c = 0:2, s(:, c + 1) = rbfSvmChunked(Z, double(y == c), Ze, 2000); end
    p = zeros(size(Fe, 1), 1);
    p(s(:, 2) > s(:, 1)) = 1;
    p(s(:, 3) > myMax(s(:, 1), s(:, 2))) = 2;
end
end

function mr = score(fid, set, src, nf, meth, t, p)
C = zeros(3, 3);
for i = 0:2, for j = 0:2, C(i + 1, j + 1) = mySum(t == i & p == j); end, end
r = zeros(1, 3);
for i = 1:3, r(i) = C(i, i) / mySum(C(i, :)); end
pr = C(2, 2) / mySum(C(:, 2));  mr = mySum(r) / 3;
v = [(C(1, 1) + C(2, 2) + C(3, 3)) / mySum(C(:)), r, mr, pr, 2 * pr * r(2) / (pr + r(2))];
fprintf(fid, '%s,%s,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', set, src, nf, meth, v);
fprintf('%-5s %-6s %d %-7s acc %.3f rec %.3f %.3f %.3f mean %.3f prec %.3f F1 %.3f\n', set, src, nf, meth, v);
end

function [F, y] = tileSet(names, suf, root, maskDir, gap)
% Features and labels of all clear, non-overlapping windows in the tiles
W = 64;  THR = [0.85 0.40 0.70 0.50];  F = [];  y = [];
for t = 1:numel(names)
    M = imread(fullfile(maskDir, [names{t} suf '_mask.png']));
    rr = [];  cc = [];  yy = [];
    for r = 1:W:size(M, 1) - W + 1
        for c = 1:W:size(M, 2) - W + 1
            if c <= gap, continue; end
            blk = M(r:r+W-1, c:c+W-1);  best = 0;  bk = 0;
            for q = 0:3
                fr = mySum(blk(:) == q) / (W * W);
                if fr > best, best = fr;  bk = q; end
            end
            if best >= THR(bk + 1), rr(end+1, 1) = r;  cc(end+1, 1) = c;  yy(end+1, 1) = bk; end %#ok<AGROW>
        end
    end
    F = [F; featurise(findTile(root, [names{t} suf]), rr, cc)]; %#ok<AGROW>
    y = [y; mod3(yy)]; %#ok<AGROW>
    fprintf('%s: %d windows\n', names{t}, numel(yy));
end
end

function f = findTile(root, name)
d = dir(fullfile(root, '**', [name '.jpg']));
assert(~isempty(d), 'tile %s not found', name);
f = fullfile(d(1).folder, d(1).name);
end

function F = featurise(file, rr, cc)
% 34 features of each 64 px window, then 34 of the 192 px area around it shrunk 3 times
I = imread(file);  [H, V, ~] = size(I);  n = numel(rr);  F = zeros(n, 68);
parfor i = 1:n
    r = rr(i);  c = cc(i);
    a = I(r:r+63, c:c+63, :);
    ri = myMin(myMax(r-64:r+127, 1), H);  ci = myMin(myMax(c-64:c+127, 1), V);
    B = double(I(ri, ci, :));
    s = zeros(64, 64, 3);
    for u = 1:3
        for v = 1:3, s = s + B(u:3:192, v:3:192, :); end
    end
    F(i, :) = [extractFeatures(a), extractFeatures(uint8(s / 9))];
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

