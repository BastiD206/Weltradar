"""Weltradar: Niederschlagsart und Wolken aus GFS (NOAA, 0,25°) als Kartenbilder."""
import json, os, time, datetime as dt
import numpy as np, pygrib, requests
from PIL import Image

OUT, W, HOURS = "site/welt", 2048, 24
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

# feine Web-Mercator-Karte, zwischen den Modellpunkten weich interpoliert
lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.arange(W) + 0.5) / W))))
y = (90 - lat) * 4
x = ((np.arange(W) + 0.5) / W * 360 - 180) % 360 * 4
y0, x0 = y.astype(int), x.astype(int)
fy, fx = (y - y0)[:, None], (x - x0)[None, :]

def smooth(a):
    r = a[y0] * (1 - fy) + a[np.minimum(y0 + 1, 720)] * fy
    return r[:, x0 % 1440] * (1 - fx) + r[:, (x0 + 1) % 1440] * fx

MM = [0.1, 0.5, 1, 2, 4, 8, 16]
RAIN = [(150, 215, 255), (96, 180, 250), (40, 130, 240), (20, 80, 210), (30, 170, 80), (250, 200, 40), (230, 50, 50)]
SNOW = [(220, 210, 255), (196, 181, 253), (167, 139, 250), (139, 92, 246), (124, 58, 237), (109, 40, 217), (91, 33, 182)]
ICE = [(249, 168, 212)] * 2 + [(236, 72, 153)] * 3 + [(190, 24, 93)] * 2

def render(data, path):
    with open("tmp.grib", "wb") as f:
        f.write(data)
    v = {}
    with pygrib.open("tmp.grib") as g:
        for m in g:
            if m.stepType == "instant":
                v[m.shortName] = smooth(np.ma.filled(m.values, 0).astype(np.float32)).astype(np.float32)
    mmh = v["prate"] * 3600
    img = np.zeros((W, W, 4), np.uint8)
    img[..., :3] = (120, 130, 150)
    img[..., 3] = np.clip((v["tcc"] - 20) * 1.8, 0, 145).astype(np.uint8)
    ice = np.maximum(v["cfrzr"], v["cicep"])
    kind = np.argmax(np.stack([v["crain"], v["csnow"], ice]), axis=0)
    for k, colors in enumerate((RAIN, SNOW, ICE)):
        m = (mmh >= 0.1) & (kind == k)
        for c in range(3):
            img[..., c][m] = np.interp(mmh[m], MM, [col[c] for col in colors])
        img[..., 3][m] = np.interp(mmh[m], [0.1, 1, 8], [150, 225, 245])
    Image.fromarray(img, "RGBA").save(path, compress_level=7)

os.makedirs(OUT, exist_ok=True)
run, first = newest_run()
frames = []
for fh in range(first, first + HOURS + 1):
    name = f"f{fh:03d}.png"
    render(fetch(run, fh), f"{OUT}/{name}")
    frames.append({"t": int((run + dt.timedelta(hours=fh)).timestamp()), "file": name})
    time.sleep(1)
# Gemessen: Niederschlagsradar USA (NOAA MRMS, gemeinfrei), letzte 2 Stunden
import gzip, io, re, zipfile
MR = "https://mrms.ncep.noaa.gov/data/2D/PrecipRate/"
merc = lambda d: np.arcsinh(np.tan(np.radians(d)))
ys = np.degrees(np.arctan(np.sinh(np.linspace(merc(55), merc(20), 2000))))
obs = []
try:
    names = sorted(set(re.findall(r"MRMS_PrecipRate_00\.00_\d{8}-\d{6}\.grib2\.gz", requests.get(MR, timeout=60).text)))
    for n, name in enumerate(names[::-1][:61:15][::-1]):
        with open("tmp.grib", "wb") as f:
            f.write(gzip.decompress(requests.get(MR + name, timeout=120).content))
        with pygrib.open("tmp.grib") as g:
            a = np.ma.filled(g[1].values, 0)
        a = a[np.clip(((55 - ys) * 100).astype(int), 0, 3499)][:, ::2]
        img = np.zeros(a.shape + (4,), np.uint8)
        m = a >= 0.1
        for c in range(3):
            img[..., c][m] = np.interp(a[m], MM, [col[c] for col in RAIN])
        img[..., 3][m] = 225
        Image.fromarray(img, "RGBA").save(f"{OUT}/o{n}.png")
        t = dt.datetime.strptime(name[-24:-9], "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
        obs.append({"t": int(t.timestamp()), "file": f"o{n}.png"})
except Exception as e:
    print("MRMS:", e)

# Gemessene Radiosonden (NOAA IGRA, etwa 1-2 Tage verzögert)
IG = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-y2d/"
STATIONS = {"GMM00010868": "München", "AUM00011120": "Innsbruck", "GMM00010739": "Stuttgart"}
def num(s, d=1):
    n = int(s)
    return None if n in (-9999, -8888) else n / d
sondes = []
try:
    index = requests.get(IG, timeout=60).text
    for sid, label in STATIONS.items():
        name = re.search(sid + r"-data[\w-]*\.txt\.zip", index).group(0)
        z = zipfile.ZipFile(io.BytesIO(requests.get(IG + name, timeout=120).content))
        out = []
        for block in z.read(z.namelist()[0]).decode().split("#")[-6:]:
            lines = block.splitlines()
            hour = int(lines[0][23:25])
            when = dt.datetime(int(lines[0][12:16]), int(lines[0][17:19]), int(lines[0][20:22]), hour % 24, tzinfo=UTC)
            lv = []
            for l in lines[1:]:
                p, h, T, dd = num(l[9:15], 100), num(l[16:21]), num(l[22:27], 10), num(l[34:39], 10)
                if p:
                    lv.append([p, h, T, None if T is None or dd is None else T - dd, num(l[40:45]), num(l[46:51], 10)])
            out.append({"t": int(when.timestamp()), "levels": lv})
        sondes.append({"name": label, "soundings": out[::-1]})
except Exception as e:
    print("IGRA:", e)
with open("site/sonde.json", "w") as f:
    json.dump(sondes, f)

north = float(np.degrees(np.arctan(np.sinh(np.pi))))
with open(f"{OUT}/manifest.json", "w") as f:
    json.dump({"bounds": [[-north, -180], [north, 180]], "frames": frames, "obs": obs}, f)
