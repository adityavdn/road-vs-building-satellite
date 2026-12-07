function lab = adsReadLabels(txtFile)
% Parse label text (B = building polygon, R = road centre line) into cell arrays.
% Line: KIND id tag e1 n1 e2 n2 ...   (OSGB metres)  (c) OpenStreetMap contributors
fid = fopen(txtFile, 'r');
if fid < 0, error('cannot open %s', txtFile); end
kind = ''; tag = {}; E = {}; N = {}; bbox = zeros(0, 4); k = 0;
while true
    ln = fgetl(fid);
    if ~ischar(ln), break; end
    sp = find(ln == ' ', 3);
    if numel(sp) < 3, continue; end
    v = sscanf(ln(sp(3)+1:end), '%f');
    e = v(1:2:end-1)'; n = v(2:2:end)';
    k = k + 1;
    kind(k) = ln(1);
    tag{k} = ln(sp(2)+1:sp(3)-1);
    E{k} = e; N{k} = n;
    bbox(k, :) = [adsMinOf(e) adsMinOf(n) adsMaxOf(e) adsMaxOf(n)];
end
fclose(fid);
lab = struct('kind', kind, 'tag', {tag}, 'e', {E}, 'n', {N}, 'bbox', bbox, 'count', k);
end

function m = adsMinOf(v)
m = v(1);
for i = 2:numel(v), if v(i) < m, m = v(i); end, end
end

function m = adsMaxOf(v)
m = v(1);
for i = 2:numel(v), if v(i) > m, m = v(i); end, end
end
