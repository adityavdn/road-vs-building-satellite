function ADS_final_tune(roeFile, oakFile, scoreFile, featFile, imgRoot, outDir)
%ADS_FINAL_TUNE  Tune the road/roof RBF-SVM: kernel width, penalty, wider view, and a mix with the forest.
% Every choice uses Roehampton cross-validation (the saved tile-grouped folds). Old Oak is scored at
% the end for the plain setup and the chosen one only. Inputs are outputs of ADS_final_train and map6.
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>
S = load(roeFile, 'y');  k = S.y(:) == 1 | S.y(:) == 2;
L = load(featFile);  Fr = L.D.Fr(k, :);  y = double(S.y(k) == 1);  y = y(:);
Q = load(scoreFile);  fold = Q.foldOf;
assert(numel(fold) == numel(y));
O = load(oakFile);  ko = find(O.y(:) == 1 | O.y(:) == 2);  yo = double(O.y(ko) == 1);  yo = yo(:);
Fo = zeros(numel(ko), 68);
for t = 1:numel(O.tileNames)
    q = find(O.tile(ko) == t);
    if ~isempty(q), Fo(q, :) = featurise(findTile(imgRoot, O.tileNames{t}), O.row(ko(q)), O.col(ko(q))); end
end
NF = [34 68];  SG = [1 0.7 0.5];  LM = [1 0.2];
cfg = zeros(12, 3);  n = 0;
for a = 1:2, for b = 1:3, for c = 1:2, n = n + 1;  cfg(n, :) = [NF(a) SG(b) LM(c)]; end, end, end
SC = zeros(numel(y), 12);
for f = 1:5
    tr = fold ~= f;  te = fold == f;  s = cell(1, 12);
    Ftr = Fr(tr, :);  Fte = Fr(te, :);  ytr = y(tr);
    parfor i = 1:12, s{i} = svm(Ftr, ytr, Fte, cfg(i, :)); end
    SC(te, :) = [s{:}];
    fprintf('fold %d done\n', f);
end
rfc = Q.SC(:, 8) - 0.5;                               % forest votes, already saved
fid = fopen(fullfile(outDir, 'tune_results.csv'), 'w');
fprintf(fid, 'set,features,sigma_mult,lambda_mult,with_forest,accuracy,auc\n');
best = -1;  pick = [1 0];
for i = 1:12
    for e = 0:1
        a = put(fid, 'CV', cfg(i, :), e, mix(SC(:, i), SC(:, i), rfc, rfc, e), y);
        if a > best, best = a;  pick = [i e]; end
    end
end
rfo = Q.SO(:, 8) - 0.5;
run = [1 0; pick];
for j = 1:2
    i = run(j, 1);  e = run(j, 2);
    so = svm(Fr, y, Fo, cfg(i, :));
    put(fid, 'OldOak', cfg(i, :), e, mix(so, SC(:, i), rfo, rfc, e), yo);
end
fclose(fid);
end

function m = mix(s, sRef, r, rRef, e)
% SVM score, plus the forest score when e = 1; both scaled by their cross-validation spread
m = s / spread(sRef) + e * r / spread(rRef);
end

function v = spread(x)
v = mySqrt(mySum(x .^ 2) / numel(x));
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

