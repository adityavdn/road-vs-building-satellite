function mask = adsStampSegment(mask, ax, ay, bx, by, hwPx, val)
% Paint every pixel within hwPx of the segment (a,b) with class val. Squared distance, no sqrt.
[H, W] = size(mask);
c0 = max(1, floor(min(ax, bx) - hwPx)); c1 = min(W, ceil(max(ax, bx) + hwPx));
r0 = max(1, floor(min(ay, by) - hwPx)); r1 = min(H, ceil(max(ay, by) + hwPx));
if c0 > c1 || r0 > r1, return; end
cx = c0:c1; ry = (r0:r1)';
dx = bx - ax; dy = by - ay; len2 = dx*dx + dy*dy;
if len2 < 1e-9, len2 = 1e-9; end
t = ((cx - ax) * dx + (ry - ay) * dy) / len2;
t(t < 0) = 0; t(t > 1) = 1;
qx = ax + t * dx; qy = ay + t * dy;
d2 = (cx - qx).^2 + (ry - qy).^2;
blk = mask(r0:r1, c0:c1);
blk(d2 <= hwPx * hwPx) = val;
mask(r0:r1, c0:c1) = blk;
end
