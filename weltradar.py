"""Weltradar: Niederschlagsart und Wolken aus GFS (NOAA, 0,25°) als Kartenbilder."""
import json, os, time, datetime as dt
import numpy as np, pygrib, requests
from PIL import Image

OUT, W, HOURS = "site/welt", 1440, 24
UTC = dt.timezone.utc
URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

def fetch(run, fh):
    p = {"dir": f"/gfs.{run:%Y%m%d}/{run:%H}/atmos", "file": f"gfs.t{run:%H}z.pgrb2.0p25.f{fh:03d}",
         "lev_surface": "on", "lev_entire_atmosphere": "on"}
    p.update({f"var_{v}": "on" for v in ("CRAIN", "CSNOW", "CFRZR", "CICEP", "PRATE", "TCDC")})
    r = requests.get(URL, params=p, timeout=120)
    r.raise_for_status()
    if r.content[:4] != b"GRIB":
        raise RuntimeError("kein GRIB")
    return r.content

def newest_run():
    now = dt.datetime.now(UTC)
    run = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for _ in range(5):
        first = int((now - run).total_seconds() // 3600)
        try:
            fetch(run, first + HOURS)
            return run, first
        except Exception:
            run -= dt.timedelta(hours=6)
    raise SystemExit("Kein GFS-Lauf gefunden")

# Zeilen und Spalten für die Web-Mercator-Projektion
lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.arange(W) + 0.5) / W))))
rows = np.clip(np.round((90 - lat) * 4).astype(int), 0, 720)

def render(data, path):
    with open("tmp.grib", "wb") as f:
        f.write(data)
    v = {}
    with pygrib.open("tmp.grib") as g:
        for m in g:
            if m.stepType == "instant":
                v[m.shortName] = np.roll(np.ma.filled(m.values, 0), 720, axis=1)[rows]
    mmh = v["prate"] * 3600
    wet = mmh >= 0.1
    img = np.zeros((W, W, 4), np.uint8)
    img[..., :3] = (100, 112, 135)
    img[..., 3] = (np.clip(v["tcc"], 0, 100) * 1.5).astype(np.uint8)
    s = np.clip(mmh / 4, 0, 1)[..., None]
    rain = np.array((96, 180, 250, 190)) + s * np.array((-66, -110, -30, 50))
    m = wet & (v["crain"] > 0.5)
    img[m] = rain[m]
    img[wet & (v["csnow"] > 0.5)] = (167, 139, 250, 225)
    img[wet & ((v["cfrzr"] > 0.5) | (v["cicep"] > 0.5))] = (236, 72, 153, 230)
    Image.fromarray(img, "RGBA").save(path, optimize=True)

os.makedirs(OUT, exist_ok=True)
run, first = newest_run()
frames = []
for fh in range(first, first + HOURS + 1):
    name = f"f{fh:03d}.png"
    render(fetch(run, fh), f"{OUT}/{name}")
    frames.append({"t": int((run + dt.timedelta(hours=fh)).timestamp()), "file": name})
    time.sleep(1)
north = float(np.degrees(np.arctan(np.sinh(np.pi))))
with open(f"{OUT}/manifest.json", "w") as f:
    json.dump({"bounds": [[-north, -180], [north, 180]], "frames": frames}, f)
