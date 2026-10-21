"""Download VIIRS S-NPP standard-processing (375 m) fire detections for the NE India box
through the FIRMS area API, 2020-2023 (2020 = fire-history year before the first samples).

Needs a free MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key) in ~/.firms_map_key.
Run from repo root:  python scripts/fetch_firms_v4.py   -> data/v4/firms_viirs_ne.csv
"""
import io
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path("data/v4")
KEY = (Path.home() / ".firms_map_key").read_text().strip()
BBOX = "87.9,21.8,97.5,29.6"  # west,south,east,north (8 NE states + margin)
START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2023-12-31")
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_SP/{bbox}/{n}/{date}"


def fetch(date, n):
    for attempt in range(5):
        r = requests.get(URL.format(key=KEY, bbox=BBOX, n=n, date=date.date()), timeout=120)
        if r.ok and not r.text.startswith(("Invalid", "Exceeding")):
            return pd.read_csv(io.StringIO(r.text))
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"FIRMS request failed for {date.date()}: {r.status_code} {r.text[:200]}")


if __name__ == "__main__":
    parts, d = [], START
    while d <= END:
        n = min(5, (END - d).days + 1)
        parts.append(fetch(d, n))
        d += pd.Timedelta(days=n)
    df = pd.concat(parts, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df.acq_date)
    assert df.acq_date.between(START, END).all()
    assert df.acq_date.dt.year.nunique() == 4, "a year came back empty"
    df.to_csv(OUT / "firms_viirs_ne.csv", index=False)
    print(f"{len(df)} detections; columns {list(df.columns)}")
    print(df.acq_date.dt.year.value_counts().sort_index().to_dict())
