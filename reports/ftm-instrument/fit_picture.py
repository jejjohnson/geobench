"""10.2: what blur, pixels and noise do to a plume, and how many leaks are seen at the end."""

import json

import jax.numpy as jnp
import numpy as np
from picture import CONFIG as PICTURE
from picture import HERE, NOISE, STEP, blur, desert, light, methane, pixels, plume
from radtrax.instrument import PointSpreadFunction
from satellites import COLUMN, HOUR, in_pixel
from satellites import CONFIG as SKY
from scipy.optimize import curve_fit
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DESERT = read_settings(HERE / "fetch_desert.py")
PPB = SKY["ppb"] / COLUMN  # ppb per kg/m2
rng = np.random.default_rng(PICTURE["seed"])


def noise_at(side, read=0.0):
    """The noise of a pixel of `side` metres, kg/m2: the light grows with its area, and `read` comes from the electronics."""
    more = (side / PICTURE["pixel"]) ** 2
    return NOISE * np.sqrt(1 / more + read**2 / more**2)


def total(extra, side):
    return float(extra.sum() * side**2)


if __name__ == "__main__":
    rate, wind, out = PICTURE["leak"], PICTURE["wind"], {}

    # the running example, step by step
    fine = tuple(round(v * DESERT["pixel"] / STEP) for v in DESERT["size"])
    ground = desert(fine)
    extra = plume(ground.shape, PICTURE["source"])
    side, wide = PICTURE["pixel"], PICTURE["blur"]
    truth = extra[..., None]
    steps = dict(truth=(truth, STEP), blur=(blur(truth, wide), STEP), pixels=(pixels(blur(truth, wide), side), side))
    out["steps"] = {k: dict(peak=float(v.max() * PPB), kilos=total(v, s)) for k, (v, s) in steps.items()}
    out["steps"]["formula"] = float(in_pixel(rate, wind, side) * PPB)
    # the same through the light: bright ground counts more
    seen = methane(pixels(blur(light(ground, extra), wide), side))
    gap = (seen - steps["pixels"][0][..., 0]) * PPB
    here = steps["pixels"][0][..., 0] * PPB > CONFIG["counts"]
    out["light"] = dict(peak=float(seen.max() * PPB), worst=float(jnp.abs(gap).max()), share=float(jnp.abs(gap)[here].max() / 1), relative=float((jnp.abs(gap)[here] / (steps["pixels"][0][..., 0] * PPB)[here]).max()), kilos=total(seen, side))
    print({k: v for k, v in out.items()})

    # even ground, a wide picture: the best pixel and the whole plume, for each pixel size behind the same lens
    shape = tuple(round(v / STEP) for v in CONFIG["wide"])
    middle = CONFIG["wide"][0] / 2
    table = []
    for s in CONFIG["pixels"]:
        # the leak in the middle of a pixel's height, and at its left edge
        row = (np.floor(middle / s) + 0.5) * s
        one = pixels(blur(plume(shape, (row, 4 * s))[..., None], wide), s)[..., 0]
        sharp = pixels(plume(shape, (row, 4 * s))[..., None], s)[..., 0]
        q = dict(side=s, formula=float(in_pixel(rate, wind, s) * PPB), sharp=float(sharp.max() * PPB), best=float(one.max() * PPB))
        for name, read in dict(photons=0.0, read=CONFIG["read"]).items():
            sd = noise_at(s, read)
            q[name] = dict(noise=float(sd * PPB), best=float(one.max() / sd), whole=float(jnp.sqrt((one**2).sum()) / sd))
        table.append(q)
        print({k: (round(v, 1) if isinstance(v, float) else v if not isinstance(v, dict) else {a: round(b, 1) for a, b in v.items()}) for k, v in q.items()})
    out["sizes"] = table

    out["blurs"] = []  # on the same wide picture, with the leak in the middle of a pixel's height
    row = (np.floor(middle / side) + 0.5) * side
    for w in CONFIG["blurs"]:
        one = pixels(blur(plume(shape, (row, 8 * side))[..., None], w), side)
        out["blurs"].append(dict(blur=w, peak=float(one.max() * PPB), kilos=total(one, side)))
    print(out["blurs"])

    # where the leak sits inside its pixel
    n = CONFIG["places"]
    places = np.array([[float(pixels(blur(plume(fine, (16 * side + (i + 0.5) / n * side, 8 * side + (j + 0.5) / n * side))[..., None], wide), side).max() * PPB) for j in range(n)] for i in range(n)])
    out["places"] = dict(low=float(places.min()), high=float(places.max()), mean=float(places.mean()), map=places.tolist())
    print("places", places.min(), places.mean(), places.max())

    # the edges of the operator
    even = jnp.ones((40, 40, 1))
    camera = PointSpreadFunction.gaussian(wide / side, kernel_size=CONFIG["edge"])
    dark = camera.apply(even)[..., 0]
    out["edges"] = dict(row=[float(v) for v in dark[20, :5]], corner=float(dark[0, 0]))
    print("edges", out["edges"])

    # releases of a known rate, as at GHGSat's test
    R = CONFIG["releases"]
    grid = tuple(round(v / STEP) for v in R["window"])
    cells = tuple(round(v / side) for v in R["window"])
    phases = [plume(grid, (R["window"][0] / 2 + rng.uniform(0, side), R["left"] + rng.uniform(0, side)), rate=1.0)[..., None] for _ in range(R["leaks"])]
    shapes = np.array([pixels(blur(p, wide), side)[..., 0] for p in phases])
    where = np.array(pixels(blur(plume(grid, (R["window"][0] / 2 + side / 2, R["left"] + side / 2), rate=1.0)[..., None], wide), side)[..., 0])
    weight = where / np.sqrt((where**2).sum())
    empty = rng.normal(size=(R["empty"], *cells)) * NOISE
    ways = dict(best=lambda z: z.max(axis=(1, 2)), whole=lambda z: (z * weight).sum(axis=(1, 2)))
    line = {k: float(np.quantile(f(empty), 1 - R["false_alarm"])) for k, f in ways.items()}
    rates = np.geomspace(*R["rates"])
    found = {k: [] for k in ways}
    for q in rates:
        z = shapes[rng.integers(len(shapes), size=R["pictures"])] * q + rng.normal(size=(R["pictures"], *cells)) * NOISE
        for k, f in ways.items():
            found[k].append(float((f(z) > line[k]).mean()))
    curve = lambda r, m, s: norm.cdf((np.log(r) - m) / s)
    out["releases"] = dict(rates=rates.tolist(), found=found, line={k: v / NOISE for k, v in line.items()})
    for k in ways:
        m, s = curve_fit(curve, rates, found[k], p0=(np.log(100), 0.3))[0]
        out["releases"][f"half_{k}"] = float(np.exp(m))
        out["releases"][f"spread_{k}"] = float(s)
    print({k: v for k, v in out["releases"].items() if k not in ("rates", "found")})
    print("mass of the pixel's noise", NOISE * PPB, "ppb; leak q=1000:", rate / HOUR, "kg/s")
    (HERE / "fits/picture.json").write_text(json.dumps(out))
