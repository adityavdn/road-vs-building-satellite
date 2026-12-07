function ADS_final_map4(roeFile, featFile, winFile, maskDir, outDir)
%ADS_FINAL_MAP4  Does adding one Old Oak tile to the training set improve the other/road/roof map?
% Run "before" trains on Roehampton only. Run "after" adds the clear windows of tq2182.
% Both are tested on the same windows of tq2082, the tile next to it.
% Training windows within GAP pixels of the shared edge are left out, so the two sets do not touch.
% Uses the window features saved by ADS_final_map3. Classes: 0 other (with construction), 1 road, 2 roof.
W = 64;  STEP = 32;  GAP = 256;  THR = [0.85 0.40 0.70 0.50];
TRAIN = 'tq2182_rgb_250_08';  TEST = 'tq2082_rgb_250_08';  NAMES = {'other', 'road', 'roof'};
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>
F = load(featFile);  S = load(roeFile);
Xo = S.X(:, :, :, S.y == 0 | S.y == 3);  no = size(Xo, 4);  Fro = zeros(no, 34);
parfor i = 1:no, Fro(i, :) = extractFeatures(Xo(:, :, :, i)); end
L = load(winFile);
[Ft, yt, ct] = tileWindows(L, TRAIN, maskDir, W, STEP, THR);
[Fe, ye]     = tileWindows(L, TEST, maskDir, W, STEP, THR);
% every second window in each direction (no overlap), away from the edge shared with the test tile
use = yt >= 0 & ct.col > GAP & myMod(ct.r, 2) == 1 & myMod(ct.c, 2) == 1;
Ft = Ft(use, :);  yt = yt(use);
ev = ye >= 0;  Fe = Fe(ev, :);  ye = ye(ev);
Fr = [F.Fr; Fro];  yr = [2 - double(F.yr == 1); zeros(no, 1)];
fid = fopen(fullfile(outDir, 'map4_results.csv'), 'w');
fprintf(fid, 'run,train_rows,accuracy,recall_other,recall_road,recall_roof,road_precision,road_precision_no_other\n');
runs = {'before', Fr, yr; 'after', [Fr; Ft], [yr; yt]};
for k = 1:2
    Ftr = runs{k, 2};  ytr = runs{k, 3};
    for q = 0:2, fprintf('%s: %d %s rows\n', runs{k, 1}, mySum(ytr == q), NAMES{q + 1}); end
    [Z, Ze] = standardiseTrainTest(Ftr, Fe);
    sA = rbfSvmChunked(Z, double(ytr > 0), Ze, 2000);           % road or roof if > 0
    b = ytr > 0;
    [Z, Ze] = standardiseTrainTest(Ftr(b, :), Fe);
    sB = rbfSvmChunked(Z, double(ytr(b) == 1), Ze, 2000);       % road if > 0
    p = zeros(numel(ye), 1);  p(sA > 0 & sB > 0) = 1;  p(sA > 0 & sB <= 0) = 2;
    C = zeros(3, 3);
    for i = 0:2, for j = 0:2, C(i + 1, j + 1) = mySum(ye == i & p == j); end, end
    rec = zeros(1, 3);
    for i = 1:3, rec(i) = C(i, i) / mySum(C(i, :)); end
    v = [(C(1, 1) + C(2, 2) + C(3, 3)) / mySum(C(:)), rec, C(2, 2) / mySum(C(:, 2)), C(2, 2) / (C(2, 2) + C(3, 2))];
    fprintf(fid, '%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', runs{k, 1}, numel(ytr), v);
    fprintf('%s acc %.3f | recall other %.3f road %.3f roof %.3f | road precision %.3f, without other %.3f\n', runs{k, 1}, v);
    disp(C);
end
fclose(fid);
end

function [Fj, lab, pos] = tileWindows(L, name, maskDir, W, STEP, THR)
% Features, label (-1 = mixed, not used) and grid position of every window in one tile
j = 0;
for q = 1:size(L.jobs, 1), if strcmp(L.jobs{q, 3}, name), j = q; end, end
assert(j > 0, 'tile %s is not in the window file', name);
Fj = L.Fw{j};  nr = L.nr(j);  nc = L.nc(j);
assert(size(Fj, 1) == nr * nc);
M = imread(fullfile(maskDir, [name '_mask.png']));
lab = -ones(nr * nc, 1);  pos.r = zeros(nr * nc, 1);  pos.c = pos.r;
for r = 1:nr
    for c = 1:nc
        k = (r - 1) * nc + c;  pos.r(k) = r;  pos.c(k) = c;
        blk = M((r-1)*STEP+1:(r-1)*STEP+W, (c-1)*STEP+1:(c-1)*STEP+W);
        best = 0;  bk = 0;
        for q = 0:3
            fr = mySum(blk(:) == q) / (W * W);
            if fr > best, best = fr;  bk = q; end
        end
        if best >= THR(bk + 1), lab(k) = bk; end
    end
end
lab(lab == 3) = 0;
pos.col = (pos.c - 1) * STEP;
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

