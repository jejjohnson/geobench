"""Tutorial 14.2: the bands that feel methane, predicted from the ones that don't. Pairs, kernels, patterns with a straight line, and a Gaussian process with an error bar."""

import numpy as np
from gp import learn, predict
from ground import linear, load, patterns, read_gas, spread
from light import save
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def features(x, count=CONFIG["features"]):
    """The map from the free bands to the numbers in which pixels are compared: each pattern as wide as the others."""
    mean, p, size = patterns(x, count)
    return lambda new: (new - mean) @ p / np.sqrt(size)


def pairs(x, y, new):
    """The one pixel that looks most like it."""
    f = features(x)
    return y[cKDTree(f(x)).query(f(new))[1]]


def kernel(x, y, new):
    """The mean of the pixels that look like it, the closest ones counting most: the reach is the distance to the last one."""
    f = features(x)
    far, who = cKDTree(f(x)).query(f(new), CONFIG["neighbours"])
    w = np.exp(-0.5 * (far / far[:, -1:] * 2) ** 2)
    return (w[..., None] * y[who]).sum(1) / w.sum(1, keepdims=True)


class Gaussian:
    """The Gaussian process on what the straight line leaves. Keeps the variance of what it predicts."""

    def __init__(self, g):
        self.g, self.cov, self.where, self.kept = g, [], [], []
        self.h = (g.r**2).mean(-1)
        self.h = self.h / np.median(self.h[g.good])

    def fit(self, k):
        g, c = self.g, CONFIG["gp"]
        see, new = g.good & (g.fold != k), g.good & (g.fold == k)
        x, y, h = g.x[see], g.y[see], self.h[see]
        base = linear(CONFIG["chosen"])
        left = y - base(x, y, x)
        column = np.nonzero(see)[1]
        for c1 in np.unique(column):  # the stripes aren't the ground's
            left[column == c1] -= left[column == c1].mean(0)
        values, vectors = np.linalg.eigh(np.cov(left.T))
        white, back = vectors / np.sqrt(values), (vectors * np.sqrt(values)).T
        f = features(x)
        order = np.random.default_rng(c["seed"] + k).permutation(len(x))
        some, more = order[: c["learn"]], order[: c["use"]]
        p, values = learn(f(x[some]), left[some] @ white, h[some], c["steps"], c["rate"])
        mean, var = predict(p, f(x[more]), left[more] @ white, h[more], f(g.x[new]), self.h[new])
        ground = np.exp(p.ground) / (np.exp(p.ground) + np.exp(p.flat) + np.exp(p.light))
        print("fold", k, "loss", values[[0, -1]].round(3), "reach", np.exp(p.reach).round(1), "ground", np.sort(ground)[::-1][:6].round(2), flush=True)
        return new, base(x, y, g.x[new]) + mean @ back, var, back

    def __call__(self):
        g = self.g
        out = np.full((*g.good.shape, g.feels.sum()), np.nan)
        cov = np.full((*g.good.shape, g.feels.sum(), g.feels.sum()), np.nan, "f4")
        for k in range(g.fold.max() + 1):
            new, mean, var, back = self.fit(k)
            out[new] = mean
            cov[new] = np.einsum("nj,ja,jb->nab", var, back, back)
        return g.even(out), cov


def score(g, guess, cov=None):
    """How far off a background is, and the gas that it fakes."""
    e = (g.y - guess)[g.good]
    gas, sure = read_gas(g, e, np.cov(e.T) if cov is None else cov)
    return gas, sure, dict(miss=float(np.sqrt((e**2).mean())), by_band=np.sqrt((e**2).mean(0)).tolist(), false=float(gas.std()), false_middle=spread(gas))


def eaten(g):
    """The patterns of all bands, learned from a scene in which some pixels hold gas: how much of that gas they explain away."""
    c = CONFIG["dirty"]
    used = g.feels | g.free
    feels = g.feels[used]
    clean = g.ln[g.good][:, used]
    rng = np.random.default_rng(c["seed"])
    shadow = np.zeros(used.sum())
    shadow[feels] = g.shadow(c["gas"])
    out = {}
    for share in c["shares"]:
        hit = rng.uniform(size=len(clean)) < share
        dirty = clean + hit[:, None] * shadow
        _, p, _ = patterns(dirty, max(c["patterns"]))
        # what is left of the plume's shadow once the patterns have had their share, along the shadow
        out[str(share)] = [float(1 - ((p[:, :k].T @ shadow) ** 2).sum() / (shadow @ shadow)) for k in c["patterns"]]
    return out


if __name__ == "__main__":
    g = load(CONFIG["scene"])
    ways, maps = {}, {}
    for name, fit in {"pairs": pairs, "kernel": kernel, "line": linear(CONFIG["chosen"])}.items():
        gas, _, ways[name] = score(g, g.even(g.hide(fit)))
        maps[name] = gas
        print(name, {k: round(v, 3) for k, v in ways[name].items() if k != "by_band"}, flush=True)
    sweep = []
    for k in CONFIG["patterns"]:
        _, _, s = score(g, g.even(g.hide(linear(k))))
        sweep.append([k, s["miss"], s["false"], s["false_middle"]])
        print(sweep[-1], flush=True)
    guess, cov = Gaussian(g)()
    _, _, ways["process"] = score(g, guess)
    gas, sure, own = score(g, guess, cov[g.good])
    ways["process"] |= dict(false_own=own["false"], false_own_middle=own["false_middle"])
    print("process", {k: round(v, 3) for k, v in ways["process"].items() if k != "by_band"})
    z = gas / sure
    edges = np.quantile(sure, np.linspace(0, 1, 11))
    bins = [[float(np.sqrt((sure[m] ** 2).mean())), float(gas[m].std()), float((np.abs(z[m]) < 1.96).mean())] for a, b in zip(edges[:-1], edges[1:], strict=True) for m in [(sure >= a) & (sure <= b)]]
    line = maps["line"]
    flat = [float(line[(sure >= a) & (sure <= b)].std()) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    print("inside 95 %:", (np.abs(z) < 1.96).mean(), "bins", np.round(bins, 2).tolist())
    np.savez_compressed("fits/bands.npz", gas=gas, sure=sure, line=line, good=g.good, rgb=g.rgb, guess=guess.astype("f4"))
    save("bands", dict(nm=g.nm[g.feels].tolist(), noise=np.sqrt((g.r[g.good] ** 2).mean(0)).tolist(), ways=ways, sweep=sweep, inside=float((np.abs(z) < 1.96).mean()), bins=bins, flat=flat, flat_inside=float((np.abs(line) < 1.96 * line.std()).mean()), eaten=eaten(g), pixels=int(g.good.sum())))
