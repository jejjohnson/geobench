import numpy as np, json, io, urllib.request, concurrent.futures as cf
from PIL import Image
from matplotlib.path import Path

z = 7
n = 2**z
k = 6371 * np.pi / 180
c = np.cos(np.radians(40.0))
tx = lambda lo: (lo + 180) / 360 * n
ty = lambda la: (1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n
x0, x1 = int(tx(-9.8)), int(tx(4.8))
y0, y1 = int(ty(44.2)), int(ty(35.8))


def get(a):
    return a, np.asarray(
        Image.open(
            io.BytesIO(
                urllib.request.urlopen(
                    f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{a[0]}/{a[1]}.png",
                    timeout=60,
                ).read()
            )
        ).convert("RGB")
    ).astype(float)


M = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256))
with cf.ThreadPoolExecutor(8) as ex:
    for (a, b), im in ex.map(
        get, [(i, j) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)]
    ):
        M[(b - y0) * 256 : (b - y0 + 1) * 256, (a - x0) * 256 : (a - x0 + 1) * 256] = (
            im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
        )
S = 8.0
O = json.load(open("outline.json"))
e = np.arange(-800, 380, S) + S / 2
nn = np.arange(3990, 4870, S) + S / 2
allp = np.concatenate([np.array(o) for o in O])
print(allp.min(0), allp.max(0))
e = np.arange(np.floor(allp[:, 0].min() / S) * S, allp[:, 0].max(), S) + S / 2
nn = np.arange(np.floor(allp[:, 1].min() / S) * S, allp[:, 1].max(), S) + S / 2
EE, NN = np.meshgrid(e, nn)
inside = np.zeros(EE.shape, bool)
for o in O:
    inside |= (
        Path(o)
        .contains_points(np.c_[EE.ravel(), NN.ravel()], radius=0)
        .reshape(EE.shape)
    )


def height(E, N):  # mean over the 8 km cell
    t = 0
    for de in (-3, -1, 1, 3):
        for dn in (-3, -1, 1, 3):
            lo = (E + de) / k / c
            la = (N + dn) / k
            t = (
                t
                + M[
                    ((ty(la) - y0) * 256).astype(int), ((tx(lo) - x0) * 256).astype(int)
                ]
            )
    return t / 16


H = np.maximum(height(EE, NN), 0)
print(EE.shape, inside.sum(), H[inside].max(), H[inside].mean())
np.savez("grid.npz", e=e, n=nn, inside=inside, h=H)
import csv

r = list(csv.DictReader(open("targets.csv")))
g = lambda q: np.array([float(a[q]) for a in r])
hs = height(g("east_km"), g("north_km"))
print(
    "station height vs tile: corr",
    np.corrcoef(hs, g("height_m"))[0, 1],
    "median abs diff",
    np.median(abs(hs - g("height_m"))),
)
