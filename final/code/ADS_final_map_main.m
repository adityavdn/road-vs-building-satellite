function ADS_final_map(featFile, jobs, outDir)
%ADS_FINAL_MAP  Sliding-window road-vs-roof map of whole 1 km tiles.
% A 64x64 window slides over each 25 cm tile with stride 32. Each window gets the 34 hand-coded
% features and the RBF-kernel SVM trained on all clean Roehampton patches (features.mat from
% ADS_final_train). The 32x32 centre of every window is painted road / roof, so the windows tile
% the image without gaps. The map is compared with the OSM mask on windows that pass the patch
% purity rule (road >= 0.40, roof >= 0.70 of the window); "other" and construction windows are
% still forced to road or roof by the 2-class model, so they are drawn but not scored.
% jobs: n x 3 cell {tileDir, maskDir, tileName}. Same BUILT-IN POLICY as ADS_midterm.m.
W = 64;  STEP = 32;  THR = [0.85 0.40 0.70 0.50];
if ~exist(outDir, 'dir'), mkdir(outDir); end
try, if isempty(gcp('nocreate')), parpool; end, catch, end %#ok<TRYNC>
F = load(featFile);  Fr = F.Fr;  yr = F.yr;
nJ = size(jobs, 1);
Fw = cell(nJ, 1);  nr = zeros(nJ, 1);  nc = zeros(nJ, 1);
for j = 1:nJ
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
[Ztr, Zte] = standardiseTrainTest(Fr, Fall);
s = rbfSvmScore(Ztr, yr, Zte);                    % road if s > 0
fprintf('scored %d windows\n', size(Fall, 1));
fid = fopen(fullfile(outDir, 'map_results.csv'), 'w');
fprintf(fid, 'tile,windows,scored,accuracy,road_recall,roof_recall,road_precision\n');
SCORES = cell(nJ, 1);  off = 0;
for j = 1:nJ
    n1 = nr(j);  n2 = nc(j);
    sj = s(off + 1:off + n1 * n2);  off = off + n1 * n2;
    S = reshape(sj, n2, n1)';                     % S(r+1, c+1) = score of window at row r, col c
    SCORES{j} = S;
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
    ev = lab == 1 | lab == 2;
    pr = S > 0;  tr = lab == 1;
    nE = mySum(ev(:));
    tp = mySum(ev(:) & tr(:) & pr(:));  tn = mySum(ev(:) & ~tr(:) & ~pr(:));
    fp = mySum(ev(:) & ~tr(:) & pr(:));  fn = mySum(ev(:) & tr(:) & ~pr(:));
    acc = (tp + tn) / nE;  rr = tp / (tp + fn);  rf = tn / (tn + fp);  pp = tp / (tp + fp);
    fprintf(fid, '%s,%d,%d,%.4f,%.4f,%.4f,%.4f\n', jobs{j, 3}, n1 * n2, nE, acc, rr, rf, pp);
    fprintf('%s: scored %d windows  acc %.3f  road recall %.3f  roof recall %.3f  road precision %.3f\n', ...
            jobs{j, 3}, nE, acc, rr, rf, pp);
    % three panels at 1/4 size: aerial | prediction on the aerial | OSM mask
    O = myFloor(myMin(size(I, 1), size(I, 2)) / 4);
    q = 4 * (1:O);
    A = I(q, q, :);
    ri = myMin(myMax(myFloor((q - 17) / STEP) + 1, 1), n1);
    ci = myMin(myMax(myFloor((q - 17) / STEP) + 1, 1), n2);
    Pm = S(ri, ci) > 0;                           % road = true
    cr = [0.93 0.20 0.15];  cb = [0.10 0.35 0.85];
    Bp = zeros(O, O, 3);
    for ch = 1:3
        Bp(:, :, ch) = Pm * cr(ch) + ~Pm * cb(ch);
    end
    Ap = uint8(0.55 * double(A) + 0.45 * 255 * Bp);
    Mq = M(q, q);
    COL = [0.55 0.55 0.55; 0.93 0.20 0.15; 0.10 0.35 0.85; 0.95 0.65 0.10];
    Bm = zeros(O, O, 3);
    for ch = 1:3
        T = zeros(O, O);
        for k = 0:3, T(Mq == k) = COL(k + 1, ch); end
        Bm(:, :, ch) = T;
    end
    Am = uint8(0.55 * double(A) + 0.45 * 255 * Bm);
    imwrite([A, Ap, Am], fullfile(outDir, [jobs{j, 3} '_map.png']));
    imwrite(uint8(255 * Bp), fullfile(outDir, [jobs{j, 3} '_pred.png']));
end
fclose(fid);
save(fullfile(outDir, 'map_scores.mat'), 'SCORES', 'jobs');
end

%% =====================================================================
% Hand-written helpers copied from ADS_midterm.m (features, standardising, RBF SVM, maths)
%% =====================================================================

