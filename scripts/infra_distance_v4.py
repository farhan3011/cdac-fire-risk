"""Distance (km) from each v4 cell centre to the nearest railway, river and major road,
from the Geofabrik north-eastern + eastern zone extracts (eastern covers Sikkim), same osmium
pattern as nb11. Download into data/v4/osm/ from https://download.geofabrik.de/asia/india.html

Run from repo root:  python scripts/infra_distance_v4.py   -> data/v4/infra_dist_v4.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmium
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import OUT, build_grid  # noqa: E402

PBFS = sorted(Path("data/v4/osm").glob("*.osm.pbf"))
UTM = "EPSG:32646"
KINDS = {
    "railway": lambda t: t.get("railway") in ("rail", "narrow_gauge", "light_rail"),
    "river": lambda t: t.get("waterway") in ("river", "canal"),
    "road": lambda t: t.get("highway") in ("motorway", "trunk", "primary", "secondary", "tertiary"),
}


class Lines(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.lines = {k: [] for k in KINDS}

    def way(self, w):
        kinds = [k for k, f in KINDS.items() if f(w.tags)]
        if not kinds:
            return
        coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(coords) >= 2:
            for k in kinds:
                self.lines[k].append(LineString(coords))


if __name__ == "__main__":
    assert PBFS, "no .osm.pbf files in data/v4/osm"
    h = Lines()
    for pbf in PBFS:
        h.apply_file(str(pbf), locations=True)
    grid = build_grid()
    pts = gpd.GeoSeries(gpd.points_from_xy(grid.lon, grid.lat), crs="EPSG:4326").to_crs(UTM)
    out = grid[["cell_id"]].copy()
    for k, lines in h.lines.items():
        assert lines, f"no {k} ways found"
        g = gpd.GeoSeries(lines, crs="EPSG:4326").to_crs(UTM)
        _, dist = g.sindex.nearest(pts, return_distance=True, return_all=False)
        out[f"dist_to_{k}_km"] = np.round(dist / 1000, 3)
        print(k, len(lines), "ways; median distance", out[f"dist_to_{k}_km"].median(), "km")
    out.to_csv(OUT / "infra_dist_v4.csv", index=False)
