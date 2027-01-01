"""Tutorial 14.6: from the error of the background to the error of the gas in a pixel, and to the error of a whole plume."""

import numpy as np
from ground import linear, load, places, plume, read_gas, spread, unit
from light import HERE, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def together(gas, good, reach):
    """The mean product of the false gas of two pixels, by how far apart they are: (rows, columns) of lags."""
    rows, columns = good.shape
    pad = (rows + reach + 1, columns + reach + 1)
    a = np.where(good, gas - gas[good].mean(), 0.0)
    f, n = np.fft.rfft2(a, pad), np.fft.rfft2(good.astype(float), pad)
    both = np.fft.irfft2(np.abs(f) ** 2, pad) / np.maximum(np.fft.irfft2(np.abs(n) ** 2, pad), 0.5)
    lag = np.arange(-reach, reach + 1)
    return both[np.ix_(lag, lag)]


def total(inside, products, reach):
    """The variance of the sum of the false gas over some pixels, (ppm m)²."""
    rows, columns = np.nonzero(inside)
    dy, dx = rows[:, None] - rows, columns[:, None] - columns
    near = (np.abs(dy) <= reach) & (np.abs(dx) <= reach)
    return products[dy[near] + reach, dx[near] + reach].sum()


def false_gas(name):
    """The gas read in a scene without a leak, with one covariance for all pixels."""
    g = load(name)
    e = g.y - g.even(g.hide(linear(CONFIG["patterns"])))
    cov = np.cov(e[g.good].T)
    out = np.full(g.good.shape, np.nan)
    out[g.good], sure = read_gas(g, e[g.good] - e[g.good].mean(0), cov)
    return g, e, cov, out


if __name__ == "__main__":
    c, reach = CONFIG, CONFIG["reach"]
    g, e, cov, gas = false_gas(c["scene"])
    h, _, _, there = false_gas(c["learn"])

    # one pixel: three error bars
    process = np.load(HERE / "fits/bands.npz")
    noise = np.einsum("nb,bc->nbc", g.r[g.good] ** 2, np.eye(g.r.shape[-1]))
    bars = {}
    for name, v in {"noise": noise, "both": cov}.items():
        found, sure = read_gas(g, e[g.good] - e[g.good].mean(0), v)
        bars[name] = (found, np.broadcast_to(sure, found.shape))
    bars["each"] = (process["gas"], process["sure"])
    pixels = {}
    for name, (found, sure) in bars.items():
        z = found / sure
        edges = np.quantile(bars["each"][1], np.linspace(0, 1, 11))
        groups = [(bars["each"][1] >= a) & (bars["each"][1] <= b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        pixels[name] = dict(says=float(np.sqrt((sure**2).mean())), is_=float(found.std()), middle=spread(found), inside=float((np.abs(z) < 1.96).mean()), three=float((z > 3).mean()), groups=[[float(np.sqrt((sure[m] ** 2).mean())), float(found[m].std()), float((np.abs(z[m]) < 1.96).mean())] for m in groups])
        print(name, {k: np.round(v, 4) for k, v in pixels[name].items() if k != "groups"})

    # squares of pixels: does the mean get better as 1/√n?
    here, away = together(gas, g.good, reach), together(there, h.good, reach)
    squares = []
    for side in c["sizes"]:
        rows, columns = (n // side for n in g.good.shape)
        cut = lambda v: v[: rows * side, : columns * side].reshape(rows, side, columns, side)
        full = cut(g.good).mean((1, 3)) > 0.95
        means = np.nanmean(np.where(cut(g.good), cut(gas), np.nan), (1, 3))[full]
        one = np.ones((side, side), bool)
        squares.append([side, float(means.std()), float(gas[g.good].std() / side), float(np.sqrt(total(one, away, reach)) / side**2), int(full.sum())])
    print("squares", np.round(squares, 0).tolist())

    # whole plumes on clean ground
    leak = c["leak"]
    kg = unit() * 30.0**2  # kg in 1 ppm m over a pixel
    rows = []
    for one in places(g, c["places"]["count"], c["places"]["seed"], leak, c["least"]):
        use = (one > c["least"]) & g.good
        w = np.full(g.good.shape, np.nan)
        w[g.good] = process["sure"]
        g_each = np.full(g.good.shape, np.nan)
        g_each[g.good] = process["gas"]
        rows.append([kg * gas[use].sum(), kg * g_each[use].sum(), kg * np.sqrt(use.sum()) * gas[g.good].std(), kg * np.sqrt((w[use] ** 2).sum()), kg * np.sqrt(total(use, away, reach)), kg * one[use].sum(), use.sum()])
    rows = np.array(rows)
    is_ = rows[:, 0] - rows[:, 0].mean()
    totals = dict(true=float(rows[:, 5].mean()), pixels=float(rows[:, 6].mean()), is_=float(rows[:, 0].std()), each=float(rows[:, 1].std()), alone=float(np.sqrt((rows[:, 2] ** 2).mean())), alone_each=float(np.sqrt((rows[:, 3] ** 2).mean())), together=float(np.sqrt((rows[:, 4] ** 2).mean())), inside_alone=float((np.abs(is_) < 1.96 * rows[:, 2]).mean()), inside_together=float((np.abs(is_) < 1.96 * rows[:, 4]).mean()), mean=float(rows[:, 0].mean()))
    print("totals, kg", totals)
    show = lambda p: dict(across=[float(p[reach, reach + d] / p[reach, reach]) for d in range(reach + 1)], along=[float(p[reach + d, reach] / p[reach, reach]) for d in range(reach + 1)])
    save("error", dict(pixels=pixels, squares=squares, totals=totals, places=rows[:, [0, 2, 4]].tolist(), here=show(here), away=show(away), noise=np.median(g.r[g.good], 0).tolist(), v=np.sqrt(np.diag(cov)).tolist(), nm=g.nm[g.feels].tolist(), target=g.target.tolist(), cov=cov.tolist()))
    np.savez_compressed("fits/error.npz", gas=gas, good=g.good, rgb=g.rgb)
