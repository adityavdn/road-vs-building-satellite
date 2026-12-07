"""Data prep only (not the ML): OSM lat/lon JSON -> plain text in OSGB metres (EPSG:27700, OSTN15 grid).
Run: PROJ_NETWORK=ON python prep_osm_to_osgb.py roehampton_osm.json roehampton_osgb.txt
Line format:  B|R  osm_id  tag  e1 n1 e2 n2 ...   (B = building polygon, R = road centre line)
Source: (c) OpenStreetMap contributors, ODbL."""
import json
import sys
from pyproj import Transformer

T = Transformer.from_crs(4326, 27700, always_xy=True)


def convert(src: str, dst: str) -> dict:
    elements = json.load(open(src))["elements"]
    counts = {"B": 0, "R": 0, "skip": 0}
    with open(dst, "w") as out:
        for el in elements:
            tags = el.get("tags", {})
            geom = el.get("geometry") or []
            if len(geom) < 2:
                counts["skip"] += 1
                continue
            lons = [p["lon"] for p in geom]
            lats = [p["lat"] for p in geom]
            es, ns = T.transform(lons, lats)
            coords = " ".join(f"{e:.1f} {n:.1f}" for e, n in zip(es, ns))
            if "building" in tags and len(geom) >= 4:
                kind, tag = "B", tags["building"]
            elif "highway" in tags and tags.get("tunnel") not in ("yes", "culvert", "building_passage"):
                kind, tag = "R", tags["highway"]
            else:
                counts["skip"] += 1
                continue
            counts[kind] += 1
            out.write(f"{kind} {el['id']} {tag.replace(' ', '_')} {coords}\n")
    return counts


if __name__ == "__main__":
    print(convert(sys.argv[1], sys.argv[2]))
