function hw = adsRoadHalfWidth(tag)
% Half width in metres of a drivable road by OSM class. 0 = not a road for us
% (footway, path, cycleway, steps ... stay "other" so pavements do not pollute the road class).
switch tag
    case {'motorway'},                          w = 14;
    case {'trunk'},                             w = 12;
    case {'primary'},                           w = 10;
    case {'secondary'},                         w = 9;
    case {'tertiary'},                          w = 8;
    case {'motorway_link','trunk_link','primary_link','secondary_link','tertiary_link'}, w = 6;
    case {'unclassified','residential','road'}, w = 6;
    case {'living_street'},                     w = 5;
    case {'service'},                           w = 4;
    otherwise,                                  w = 0;
end
hw = w / 2;
end
