function ads_run_masks(tileDir, labelTxt, outDir)
% Step A of the final project: OSM labels -> class mask per 25 cm aerial tile + a 1/8-scale QA overlay.
% tileDir: folder holding tqXXXX_*.jpg and .jgw.  outDir gets <tile>_mask.png and <tile>_overlay.png.
if ~exist(outDir, 'dir'), mkdir(outDir); end
lab = adsReadLabels(labelTxt);
fprintf('labels: %d features\n', lab.count);
files = dir(fullfile(tileDir, '*.jpg'));
for i = 1:numel(files)
    name = files(i).name(1:end-4);
    jgw = fscanf(fopen(fullfile(tileDir, [name '.jgw'])), '%f'); fclose('all');
    px = jgw(1); x0 = jgw(5); y0 = jgw(6);
    img = imread(fullfile(tileDir, files(i).name));
    [H, W, ~] = size(img);
    mask = adsMakeMask(lab, x0, y0, H, W, px);
    imwrite(mask, fullfile(outDir, [name '_mask.png']));
    small = img(1:8:end, 1:8:end, :); ms = mask(1:8:end, 1:8:end);
    ov = double(small); cols = [0 0 0; 30 90 255; 255 40 40; 255 170 0];
    for ch = 1:3
        plane = ov(:, :, ch);
        for cl = 1:3
            hit = ms == cl;
            plane(hit) = 0.5 * plane(hit) + 0.5 * cols(cl + 1, ch);
        end
        ov(:, :, ch) = plane;
    end
    imwrite(uint8(ov), fullfile(outDir, [name '_overlay.png']));
    n = double(numel(mask));
    fprintf('%s  road %.1f%%  roof %.1f%%  constr %.2f%%\n', name, 100*sum(mask(:)==1)/n, 100*sum(mask(:)==2)/n, 100*sum(mask(:)==3)/n);
end
end
