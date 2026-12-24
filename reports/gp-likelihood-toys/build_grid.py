import numpy as np, subprocess, io, json, concurrent.futures as cf
from PIL import Image

Z = 7
n = 2**Z
tx = lambda lo: (lo + 180) / 360 * n
ty = lambda la: (1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n
x0, x1 = int(tx(-9.6)), int(tx(4.6))
y0, y1 = int(ty(44)), int(ty(35.8))


def g(a):
    x, y = a
    b = subprocess.run(
        [
            "curl",
            "-sS",
            "--retry",
            "3",
            "-m",
            "30",
            f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png",
        ],
        capture_output=True,
        check=True,
    ).stdout
    p = np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).astype(float)
    return a, p[..., 0] * 256 + p[..., 1] + p[..., 2] / 256 - 32768


M = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256))
with cf.ThreadPoolExecutor(8) as e:
    for (x, y), t in e.map(
        g, [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    ):
        M[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = t
lon = np.arange(-9.4, 4.4001, 0.04)
lat = np.arange(35.9, 43.9001, 0.04)
o = np.linspace(-0.0133, 0.0133, 3)
H = np.zeros((lat.size, lon.size))
for a in o:
    for b in o:
        c = ((tx(lon + a) - x0) * 256).astype(int)
        r = ((ty(lat + b) - y0) * 256).astype(int)
        H += M[np.ix_(r, c)] / 9
from matplotlib.path import Path

f = [
    q
    for q in json.load(open("dem/ne.geojson"))["features"]
    if q["properties"]["ADMIN"] == "Spain"
][0]
G = np.c_[np.meshgrid(lon, lat)[0].ravel(), np.meshgrid(lon, lat)[1].ravel()]
m = np.zeros(len(G), bool)
outs = []
for poly in f["geometry"]["coordinates"]:
    q = np.array(poly[0])
    outs.append(q)
    m |= Path(q).contains_points(G)
m = m.reshape(H.shape)
import pandas as pd

t = pd.read_csv("targets.csv")
i = ((t.latitude - 35.9) / 0.04).round().astype(int).clip(0, lat.size - 1)
j = ((t.longitude + 9.4) / 0.04).round().astype(int)
d = H[i, j] - t.height_m
print(
    H.shape,
    m.sum(),
    H[m].min(),
    H[m].max(),
    "grid minus station",
    d[t.latitude > 36].describe().round(0).to_dict(),
    np.corrcoef(H[i, j], t.height_m)[0, 1],
)
np.savez_compressed(
    "gp/spain_grid.npz",
    longitude=lon,
    latitude=lat,
    height_m=np.maximum(H, 0).round(1),
    is_spain=m,
    border=np.concatenate([np.r_[q, [[np.nan, np.nan]]] for q in outs]),
)
