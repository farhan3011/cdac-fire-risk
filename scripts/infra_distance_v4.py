"""Distance (km) from each v4 cell centre to the nearest railway, river and major road,
from the Geofabrik north-eastern + eastern zone extracts (eastern covers Sikkim), same osmium
pattern as nb11. Download into data/v4/osm/ from https://download.geofabrik.de/asia/india.html

Also distance to tea estates (OSM) and to protected-area / reserve-forest edges (WDPA, data/v4/wdpa_ne.geojson,
fetched from Earth Engine by fetch_wdpa() if missing).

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
    "tea_estate": lambda t: "tea" in (t.get("crop", "") + t.get("produce", "")).lower()
    or any(k in t.get("name", "").lower() for k in ("tea estate", "tea garden")),
}
# WDPA (WCMC/WDPA/current/polygons, India, simplified 100 m), downloaded with wdpa_ne.geojson below
WDPA = OUT / "wdpa_ne.geojson"
STRICT_PA = {"National Park", "Wildlife Sanctuary", "Wildlife Sanctuary/ Bird Sanctuary",
             "World Heritage Site (natural or mixed)", "Conservation Reserve", "Biodiversity Heritage Site"}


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


def fetch_wdpa():
    import ee
    import requests
    ee.Initialize(project="fire-risk-analysis-497821")
    pa = ee.FeatureCollection("WCMC/WDPA/current/polygons") \
        .filterBounds(ee.Geometry.Rectangle([87.9, 21.8, 97.5, 29.6])).filter(ee.Filter.eq("ISO3", "IND")) \
        .select(["DESIG_ENG", "NAME"]).map(lambda f: f.simplify(100))
    r = requests.get(pa.getDownloadURL(filetype="geojson"), timeout=600)
    r.raise_for_status()
    WDPA.write_bytes(r.content)


if __name__ == "__main__":
    if not WDPA.exists():
        fetch_wdpa()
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

    # forest-edge pressure: distance to the boundary of strict protected areas and of reserve forests
    pa = gpd.read_file(WDPA).explode(index_parts=False)  # simplify() leaves GeometryCollections
    pa = pa[pa.geom_type == "Polygon"].to_crs(UTM)
    for name, sub in [("protected_area", pa[pa.DESIG_ENG.isin(STRICT_PA)]),
                      ("reserve_forest", pa[~pa.DESIG_ENG.isin(STRICT_PA)])]:
        poly = sub.geometry.union_all()
        out[f"inside_{name}"] = pts.within(poly).astype(int).to_numpy()
        out[f"dist_to_{name}_edge_km"] = np.round(pts.distance(poly.boundary).to_numpy() / 1000, 3)
        print(name, len(sub), "polygons; share of cells inside", out[f"inside_{name}"].mean().round(3))
    out.to_csv(OUT / "infra_dist_v4.csv", index=False)
