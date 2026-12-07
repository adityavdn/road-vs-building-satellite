function adsCutPatches(tileDir, maskDir, outFile, perClass, thr)
% Cut 64x64 patches on a non-overlapping grid from every tile, label each from the class mask.
% Label = the class with the largest pixel fraction, kept only if that fraction >= thr(class).
%   class 0 other, 1 road, 2 roof, 3 construction  ->  thr = [other road roof construction]
% Per tile, at most perClass random patches per class (seeded, so it is repeatable).
% Saves X (64x64x3xN uint8), y (N x 1, 0..3), tile (N x 1), row, col (pixel of the patch corner), tileNames.
% Plumbing only (file I/O, sampling): no ML here.
if nargin < 4, perClass = 120; end
if nargin < 5, thr = [0.85 0.40 0.70 0.50]; end
P = 64;
files = dir(fullfile(tileDir, '*.jpg'));
rng(1);
Xc = {}; yc = {}; tc = {}; rc = {}; cc = {}; names = {};
eligible = zeros(1, 4); kept = zeros(1, 4);
for f = 1:numel(files)
    name = files(f).name(1:end-4);
    mf = fullfile(maskDir, [name '_mask.png']);
    if ~exist(mf, 'file'), fprintf('skip %s (no mask)\n', name); continue; end
    img = imread(fullfile(tileDir, files(f).name));
    m = imread(mf);
    nr = floor(size(img, 1) / P); nc = floor(size(img, 2) / P);
    lab = -ones(nr, nc);
    for r = 1:nr
        for c = 1:nc
            blk = m((r-1)*P+1:r*P, (c-1)*P+1:c*P);
            best = 0; bk = 0;
            for k = 0:3
                fr = sum(blk(:) == k) / (P * P);
                if fr > best, best = fr; bk = k; end
            end
            if best >= thr(bk + 1), lab(r, c) = bk; end
        end
    end
    names{end+1} = name; %#ok<AGROW>
    for k = 0:3
        idx = find(lab(:) == k);
        eligible(k+1) = eligible(k+1) + numel(idx);
        if numel(idx) > perClass
            p = randperm(numel(idx)); idx = idx(p(1:perClass));
        end
        kept(k+1) = kept(k+1) + numel(idx);
        Xk = zeros(P, P, 3, numel(idx), 'uint8'); rk = zeros(numel(idx), 1); ck = rk;
        for i = 1:numel(idx)
            [r, c] = ind2sub([nr nc], idx(i));
            Xk(:, :, :, i) = img((r-1)*P+1:r*P, (c-1)*P+1:c*P, :);
            rk(i) = (r-1)*P + 1; ck(i) = (c-1)*P + 1;
        end
        Xc{end+1} = Xk; yc{end+1} = k * ones(numel(idx), 1); %#ok<AGROW>
        tc{end+1} = numel(names) * ones(numel(idx), 1); rc{end+1} = rk; cc{end+1} = ck; %#ok<AGROW>
    end
    fprintf('%s done\n', name);
end
X = cat(4, Xc{:}); y = cat(1, yc{:}); tile = cat(1, tc{:}); row = cat(1, rc{:}); col = cat(1, cc{:});
tileNames = names; classNames = {'other', 'road', 'roof', 'construction'};
save(outFile, 'X', 'y', 'tile', 'row', 'col', 'tileNames', 'classNames', 'thr', '-v7');
fprintf('class      eligible   kept\n');
for k = 0:3, fprintf('%-12s %8d %6d\n', classNames{k+1}, eligible(k+1), kept(k+1)); end
fprintf('saved %d patches to %s\n', numel(y), outFile);
end
