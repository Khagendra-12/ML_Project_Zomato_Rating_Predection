"""
Data collection via API: pull restaurants / cafes / fast-food places in Chandigarh
from the OpenStreetMap Overpass API (free, no key needed) and save them as a CSV.

Run from the project root:
    python scripts/collect_chandigarh_osm.py

Output: data/chandigarh_osm.csv
"""
import sys
import time
import json
import requests
import pandas as pd

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# Preferred: administrative area for Chandigarh (ISO code IN-CH).
QUERY_AREA = """
[out:json][timeout:90];
area["ISO3166-2"="IN-CH"]->.a;
(
  nwr["amenity"~"^(restaurant|cafe|fast_food)$"](area.a);
);
out center tags;
"""

# Fallback: rough bounding box around Chandigarh (south, west, north, east).
QUERY_BBOX = """
[out:json][timeout:90];
(
  nwr["amenity"~"^(restaurant|cafe|fast_food)$"](30.64,76.68,30.80,76.88);
);
out center tags;
"""

OUT_CSV = "data/chandigarh_osm.csv"


def run_query(query, retries=2):
    headers = {"User-Agent": "college-ml-project/1.0 (educational use)"}
    for url in ENDPOINTS:
        for attempt in range(retries):
            try:
                print(f"Querying {url} (attempt {attempt + 1}) ...")
                r = requests.post(url, data={"data": query}, headers=headers, timeout=120)
                if r.status_code == 200:
                    return r.json()
                print("  status", r.status_code)
            except (requests.RequestException, json.JSONDecodeError) as e:
                print("  error:", e)
            time.sleep(3)
    return None


def parse_elements(payload):
    """Overpass JSON -> tidy DataFrame (one row per place)."""
    rows = []
    for el in payload.get("elements", []):
        tags = el.get("tags", {})
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        rows.append({
            "osm_id": f'{el.get("type", "x")}/{el.get("id")}',
            "name": tags.get("name", ""),
            "amenity": tags.get("amenity", ""),
            # OSM stores cuisines like "indian;chinese" (lowercase, ';' separated)
            "cuisine": tags.get("cuisine", ""),
            "lat": lat,
            "lon": lon,
            "opening_hours": tags.get("opening_hours", ""),
            "addr_street": tags.get("addr:street", ""),
            "addr_suburb": tags.get("addr:suburb", ""),
            "website": tags.get("website", ""),
            "takeaway": tags.get("takeaway", ""),
            "delivery": tags.get("delivery", ""),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("osm_id").reset_index(drop=True)
    return df


def main():
    payload = run_query(QUERY_AREA)
    if not payload or not payload.get("elements"):
        print("Area query returned nothing, trying bounding-box fallback ...")
        payload = run_query(QUERY_BBOX)
    if not payload:
        print("Could not reach any Overpass server. Check your internet and try again.")
        sys.exit(1)

    df = parse_elements(payload)
    if df.empty:
        print("No places returned.")
        sys.exit(1)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} places to {OUT_CSV}")
    print("Named places:", (df['name'] != '').sum(), "| with cuisine tag:", (df['cuisine'] != '').sum())


if __name__ == "__main__":
    main()
