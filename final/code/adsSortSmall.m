function v = adsSortSmall(v)
% Insertion sort for the few edge crossings of one scan line (hand-coded, no sort()).
for i = 2:numel(v)
    x = v(i); j = i - 1;
    while j >= 1 && v(j) > x
        v(j+1) = v(j); j = j - 1;
    end
    v(j+1) = x;
end
end
