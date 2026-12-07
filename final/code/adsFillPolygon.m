function mask = adsFillPolygon(mask, c, r, val)
% Even-odd scan-line fill of the polygon (c = columns, r = rows, pixel units) with class val.
[H, W] = size(mask);
if c(1) ~= c(end) || r(1) ~= r(end), c(end+1) = c(1); r(end+1) = r(1); end
n = numel(c) - 1;
rmin = max(1, ceil(min(r))); rmax = min(H, floor(max(r)));
y1 = r(1:n); y2 = r(2:n+1); x1 = c(1:n); x2 = c(2:n+1);
for y = rmin:rmax
    sel = (y1 <= y & y2 > y) | (y2 <= y & y1 > y);
    if ~any(sel), continue; end
    xs = x1(sel) + (y - y1(sel)) .* (x2(sel) - x1(sel)) ./ (y2(sel) - y1(sel));
    xs = adsSortSmall(xs);
    for j = 1:2:numel(xs) - 1
        ca = max(1, ceil(xs(j))); cb = min(W, floor(xs(j+1)));
        if ca <= cb, mask(y, ca:cb) = val; end
    end
end
end
