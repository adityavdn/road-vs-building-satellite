function mask = adsMakeMask(lab, x0, y0, H, W, px)
% Class mask for one aerial tile: 0 other, 1 road, 2 roof, 3 construction.
% x0,y0 = OSGB coords of the CENTRE of the top-left pixel (world file lines 5,6); px = pixel size (m).
% Construction areas (C) first, then roads (R), then buildings (B): a roof wins over a road, a road over a site.
mask = zeros(H, W, 'uint8');
e0 = x0 - px/2; e1 = e0 + W*px; n1 = y0 + px/2; n0 = n1 - H*px;
for pass = 1:3
    for k = 1:lab.count
        if pass == 1 && lab.kind(k) ~= 'C', continue; end
        if pass == 2 && lab.kind(k) ~= 'R', continue; end
        if pass == 3 && lab.kind(k) ~= 'B', continue; end
        m = 0;
        if pass == 2
            m = adsRoadHalfWidth(lab.tag{k});
            if m == 0, continue; end
        end
        b = lab.bbox(k, :);
        if b(3) < e0 - m || b(1) > e1 + m || b(4) < n0 - m || b(2) > n1 + m, continue; end
        c = (lab.e{k} - x0) / px + 1;
        r = (y0 - lab.n{k}) / px + 1;
        if pass == 2
            for s = 1:numel(c) - 1
                mask = adsStampSegment(mask, c(s), r(s), c(s+1), r(s+1), m / px, 1);
            end
        elseif pass == 1
            mask = adsFillPolygon(mask, c, r, 3);
        else
            val = 2;
            if strcmp(lab.tag{k}, 'construction'), val = 3; end
            mask = adsFillPolygon(mask, c, r, val);
        end
    end
end
end
