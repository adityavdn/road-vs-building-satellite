function ADS_final_more(scoreFile, featFile, roeFile, imgRoot, maskDir, outDir)
%ADS_FINAL_MORE  Road/roof RBF-SVM trained on every clear Roehampton square, not at most 120 per class and tile.
% Tiles stay in the folds used by ADS_final_train. Each fold is tested on the same squares as before,
% so the accuracy can be compared with the tuning run. Old Oak is not used here.
THR = [0.85 0.40 0.70 0.50];  W = 64;
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>
S = load(roeFile, 'y', 'tile', 'tileNames', 'row', 'col');
k = find(S.y(:) == 1 | S.y(:) == 2);  L = load(featFile);
Fv = L.D.Fr(k, :);  yv = double(S.y(k) == 1);  yv = yv(:);
Q = load(scoreFile);  fv = Q.foldOf(:);  tv = S.tile(k);
ff = fullfile(outDir, 'features.mat');
if exist(ff, 'file')
    E = load(ff);  F = E.F;  y = E.y;  fold = E.fold;
else
    F = [];  y = [];  fold = [];
    for t = 1:numel(S.tileNames)
        q = find(tv == t);
        if isempty(q), continue; end
        M = imread(fullfile(maskDir, [S.tileNames{t} '_mask.png']));
        rr = [];  cc = [];  yy = [];
        for r = 1:W:size(M, 1) - W + 1
            for c = 1:W:size(M, 2) - W + 1
                blk = M(r:r+W-1, c:c+W-1);  best = 0;  bk = 0;
                for u = 0:3
                    fr = mySum(blk(:) == u) / (W * W);
                    if fr > best, best = fr;  bk = u; end
                end
                if (bk == 1 || bk == 2) && best >= THR(bk + 1)
                    rr(end+1, 1) = r;  cc(end+1, 1) = c;  yy(end+1, 1) = bk == 1; %#ok<AGROW>
                end
            end
        end
        F = [F; featurise(findTile(imgRoot, S.tileNames{t}), rr, cc)]; %#ok<AGROW>
        y = [y; yy];  fold = [fold; fv(q(1)) * ones(numel(yy), 1)]; %#ok<AGROW>
    end
    y = double(y);  save(ff, 'F', 'y', 'fold');
end
fprintf('training squares %d (road %d), test squares %d\n', numel(y), mySum(y), numel(yv));
cfg = [34 0.5 0.2; 68 0.5 0.2; 68 0.5 0.05; 68 0.35 0.2; 68 0.35 0.05];
nC = size(cfg, 1);  SC = zeros(numel(yv), nC);
for f = 1:5
    tr = fold ~= f;  te = fv == f;  s = cell(1, nC);
    A = F(tr, :);  b = y(tr);  T = Fv(te, :);
    parfor i = 1:nC, s{i} = svm(A, b, T, cfg(i, :)); end
    SC(te, :) = [s{:}];
end
fid = fopen(fullfile(outDir, 'more_results.csv'), 'w');
fprintf(fid, 'set,features,sigma_mult,lambda_mult,with_forest,accuracy,auc\n');
for i = 1:nC, put(fid, 'CV', cfg(i, :), 0, SC(:, i), yv); end
fclose(fid);
end

function a = put(fid, set, c, e, s, y)
a = mySum((s > 0) == (y == 1)) / numel(y);
R = binaryMetrics(s, 0, y);
fprintf(fid, '%s,%d,%.1f,%.1f,%d,%.4f,%.4f\n', set, c, e, a, R(8));
fprintf('%-6s %d sig %.1f lam %.1f rf %d acc %.4f auc %.4f\n', set, c, e, a, R(8));
end

function s = svm(Ftr, ytr, Fte, c)
% Same training as rbfSvmScore, with sigma and lambda scaled by c(2) and c(3)
[Z, Ze] = standardiseTrainTest(Ftr(:, 1:c(1)), Fte(:, 1:c(1)));
n = size(Z, 1);  t = 2 * ytr - 1;  lam = c(3) / n;
sq = mySum(Z .^ 2, 2);  D2 = myMax(sq + sq' - 2 * (Z * Z'), 0);
sub = 1:4:n;  Ds = mySqrt(D2(sub, sub));  Ds = Ds(upperMask(numel(sub)));
sig = c(2) * quantileOf(mySort(Ds), 0.5);
K = myExp(-D2 / (2 * sig ^ 2));  b = 0;  beta = zeros(n, 1);  ba = beta;  bb = 0;
for it = 1:3000
    act = t .* (K * beta + b) < 1;  eta = 1 / (lam * it);
    beta = (1 - eta * lam) * beta + eta / n * (t .* act);
    b = b + 0.5 / mySqrt(it) * mySum(t(act)) / n;
    if it > 1500, ba = ba + beta;  bb = bb + b; end
end
Ke = myExp(-myMax(mySum(Ze .^ 2, 2) + sq' - 2 * (Ze * Z'), 0) / (2 * sig ^ 2));
s = (Ke * ba + bb) / 1500;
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

