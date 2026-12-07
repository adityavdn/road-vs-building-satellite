function ADS_final_map5(roeFile, featFile, winFile, maskDir, outDir)
%ADS_FINAL_MAP5  Neighbour clean-up of the three-class map.
% Groups of touching "road" windows smaller than S take the commonest class around them.
% S is chosen on tq2182 (best road F1) with the Roehampton-only model, which has not seen that tile.
% It is then fixed and scored on tq2082. Classes: 0 other, 1 road, 2 roof.
W = 64;  STEP = 32;  THR = [0.85 0.40 0.70 0.50];  SIZES = [1 2 3 5 8 12 20 40 80];   % 1 = no clean-up
TILES = {'tq2182_rgb_250_08', 'tq2082_rgb_250_08'};                                 % choose, test
selfCheck();
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool('Threads'); end, catch, end %#ok<TRYNC>
F = load(featFile);  S = load(roeFile);
Xo = S.X(:, :, :, S.y == 0 | S.y == 3);  no = size(Xo, 4);  Fro = zeros(no, 34);
parfor i = 1:no, Fro(i, :) = extractFeatures(Xo(:, :, :, i)); end
L = load(winFile);  Fw = cell(1, 2);  lab = Fw;  dims = Fw;
for t = 1:2
    [Fw{t}, lab{t}, pos] = tileWindows(L, TILES{t}, maskDir, W, STEP, THR);
    dims{t} = [myMax(pos.r), myMax(pos.c)];
end
n1 = size(Fw{1}, 1);  Fte = [Fw{1}; Fw{2}];
[Z, Ze] = standardiseTrainTest([F.Fr; Fro], Fte);
sA = rbfSvmChunked(Z, [ones(size(F.Fr, 1), 1); zeros(no, 1)], Ze, 2000);
[Z, Ze] = standardiseTrainTest(F.Fr, Fte);
sB = rbfSvmChunked(Z, double(F.yr == 1), Ze, 2000);
p = zeros(size(Fte, 1), 1);  p(sA > 0 & sB > 0) = 1;  p(sA > 0 & sB <= 0) = 2;
P = {p(1:n1), p(n1+1:end)};
fid = fopen(fullfile(outDir, 'map5_results.csv'), 'w');
fprintf(fid, 'tile,S,accuracy,recall_other,recall_road,recall_roof,road_precision,road_f1\n');
best = -1;  bestS = 1;
for q = 1:numel(SIZES)
    f1 = score(fid, TILES{1}, SIZES(q), P{1}, lab{1}, dims{1});
    if f1 > best, best = f1;  bestS = SIZES(q); end
end
fprintf('chosen S = %d\n', bestS);
score(fid, TILES{2}, 1, P{2}, lab{2}, dims{2});
score(fid, TILES{2}, bestS, P{2}, lab{2}, dims{2});
fclose(fid);
end

function f1 = score(fid, name, S, p, lab, d)
% Clean the map with size S, print and save its scores, and return the road F1
G = cleanRoads(reshape(p, d(2), d(1))', S)';
ev = lab >= 0;  g = G(:);  g = g(ev);  t = lab(ev);
C = zeros(3, 3);
for i = 0:2, for j = 0:2, C(i + 1, j + 1) = mySum(t == i & g == j); end, end
r = zeros(1, 3);
for i = 1:3, r(i) = C(i, i) / mySum(C(i, :)); end
pr = C(2, 2) / mySum(C(:, 2));  f1 = 2 * pr * r(2) / (pr + r(2));
v = [(C(1, 1) + C(2, 2) + C(3, 3)) / mySum(C(:)), r, pr, f1];
fprintf(fid, '%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', name, S, v);
fprintf('%s S=%d acc %.3f rec %.3f %.3f %.3f prec %.3f F1 %.3f\n', name(1:6), S, v);
end

function H = cleanRoads(G, S)
% Give each 8-connected road group with fewer than S windows the commonest class on its border
[n, m] = size(G);  H = G;  seen = false(n, m);
for s = 1:n * m
    if seen(s) || G(s) ~= 1, continue; end
    stack = s;  seen(s) = true;  group = [];  votes = [0 0 0];
    while ~isempty(stack)
        k = stack(end);  stack(end) = [];  group(end + 1) = k; %#ok<AGROW>
        r = myMod(k - 1, n) + 1;  c = (k - r) / n + 1;
        for a = myMax(r - 1, 1):myMin(r + 1, n)
            for b = myMax(c - 1, 1):myMin(c + 1, m)
                if G(a, b) ~= 1
                    votes(G(a, b) + 1) = votes(G(a, b) + 1) + 1;
                elseif ~seen(a, b)
                    seen(a, b) = true;  stack(end + 1) = a + (b - 1) * n; %#ok<AGROW>
                end
            end
        end
    end
    if numel(group) < S
        if votes(3) > votes(1), H(group) = 2; else, H(group) = 0; end
    end
end
end

function selfCheck()
% A lone road window goes; a strip of four stays
G = zeros(5);  G(1, :) = 2;  G(3, 1:4) = 1;  G(5, 5) = 1;
H = cleanRoads(G, 3);
assert(H(5, 5) == 0 && mySum(H(3, :) == 1) == 4);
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

