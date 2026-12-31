"""The numbers of tutorial 13.7: does it matter how steep the land is, and which way it faces, on the wettest day of the year? All 706 gauges teach, a tenth of them or of the land is hidden at a time."""

import json

import jax.numpy as jnp
import numpy as np
from fields import CONFIG as FIELDS, HERE, Votes, ball, dials, said
from fit_covariates import design, features
from hillside import CONFIG as HILLS, LAND, each, blown, foretell, lift, model, network, places, rain_wind, settle, slopes, solve, wind_dials, winds, worth_of
from rain import judged, summed_up

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ENDS = tuple(FIELDS["ends"])
told = lambda draws, axis=0, weights=None: np.moveaxis(np.quantile(draws, ENDS, axis=axis, weights=weights, method="inverted_cdf" if weights is not None else "linear"), 0, -1)


class Kind:
    """One way to use the rise of the land: the places, made from the gauges that teach."""

    def __init__(self, name, net, rise, wind=None):
        self.name, self.net, self.wind = name, net, wind
        self.model = model(dict(steep=1, one=2, lift=1).get(name, 0), name in ("own", "shuffled"))
        if name == "shuffled":  # each gauge gets the hillside of another one
            rise = rise[np.random.default_rng([CONFIG["seed"], 1]).permutation(len(rise))]
        self.rise = rise

    def more(self, X, rise, teach):
        """The features beside the land."""
        if self.name == "steep":
            return np.hypot(*rise.T)
        if self.name == "one":
            return rise
        if self.name == "lift":
            mean, days = self.wind
            return lift(blown(X, self.net.X[teach], mean[teach], days[teach]), rise)
        return None

    def gauges(self, teach):
        return places(self.net.X, self.net.land, self.rise, self.more(self.net.X, self.rise, teach))

    def cells(self, X, land, rise):
        return places(X, land, rise, self.more(X, rise, np.full(len(self.net.X), True)))


def hidden(fit, kind, folds, rng):
    """Every gauge asked when its fold is hidden: nats and chance of each year, and the middle of its log-location. The draws of the dials are weighted anew each time."""
    net, m = kind.net, kind.model
    T = jnp.asarray(fit.even(CONFIG["dials"]))
    all_in = kind.gauges(np.full(len(net.y), True))
    before = np.array(each(lambda t: float(solve(t, m.sheet, m.gust, all_in, net.votes)[0]), T))
    nats, chance = (np.full(net.y.shape, np.nan) for _ in range(2))
    guess, worst = np.empty(len(net.y)), np.inf
    for k in np.unique(folds):
        out = folds == k
        votes = Votes(*(jnp.asarray(v) for v in net.votes.without(out)))
        P = kind.gauges(~out)
        found = each(lambda t: [np.asarray(v) for v in foretell(t, m.sheet, m.gust, P, votes, P.at(out))], T)
        w = np.array([f[2] for f in found]) - before
        w = np.exp(w - w.max())
        w /= w.sum()
        worst = min(worst, 1 / (w**2).sum())
        pick = rng.choice(len(T), CONFIG["draws"], p=w)
        z = rng.normal(size=(len(pick), out.sum(), 3))
        d = np.stack([found[i][0] + np.einsum("jkl,jl->jk", np.linalg.cholesky(found[i][1]), e) for i, e in zip(pick, z, strict=True)])
        nats[out], chance[out] = judged(d, net.y[out])
        guess[out] = np.median(d[..., 0], 0)
    return nats, chance, guess, worst


def blocks(where, seed):
    """Blocks of land, a few of them in each fold; and the block of each gauge."""
    a, b = CONFIG["block"]
    name = np.floor(where.lat / a).to_numpy() * 1000 + np.floor(where.lon / b).to_numpy()
    _, block = np.unique(name, return_inverse=True)
    return block, (np.random.default_rng(seed).permutation(block.max() + 1) % CONFIG["folds"])[block]


def gain(nats, base, block, rng):
    """How many nats a model is better than another one, over all years, with a range from whole blocks drawn again."""
    each_block = np.bincount(block, np.nansum(nats - base, 1))
    again = each_block[rng.integers(len(each_block), size=(CONFIG["redrawn"], len(each_block)))].sum(1)
    return [float(each_block.sum()), *np.quantile(again, ENDS[1:]).tolist()]


if __name__ == "__main__":
    seed = CONFIG["seed"]
    net, widths = network()
    n = len(net.y)
    rises = net.rises[widths.index(CONFIG["width"])]
    wind = winds(net.where)
    teach = np.full(n, True)
    block, by_block = blocks(net.where, seed)
    by_gauge = np.random.default_rng(seed).permutation(n) % CONFIG["folds"]
    high = net.where.altitude.to_numpy() > CONFIG["high"]
    long = np.isfinite(net.y).sum(1) >= CONFIG["long"]
    middle = said(net.votes)[0][:, 0]
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    C, ground = ball(cells["lat"], cells["lon"]), design(features(cells, cells["height"]), LAND)
    with np.load(HERE / "hillsides/rises.npz") as f:
        cell_rises = f["cells"][widths.index(CONFIG["width"])].astype(float) / HILLS["rise"]
    out, maps, start, base = {}, dict(cell_rise=cell_rises, gauge_rise=rises, block=block), None, {}
    for name in ("land", "steep", "one", "shuffled", "own", "lift"):
        kind = Kind(name, net, rises, wind)
        P = kind.gauges(teach)
        fit = settle(kind.model, P, net.votes, seed=seed, start=start)
        start = fit.top if start is None else start
        size, length, own = np.moveaxis(np.array([dials(jnp.asarray(t[:9]), kind.model.sheet) for t in fit.t]), 1, 0)
        row = dict(
            evidence=fit.evidence,
            worth=fit.worth(),
            told={k: told(v, weights=np.tile(fit.weight[:, None], 3)).tolist() for k, v in dict(size=size, length=length, own=own).items()},
        )
        if kind.model.gust:
            row["wind"] = told(np.array([wind_dials(t) for t in fit.t]), weights=np.tile(fit.weight[:, None], 2)).tolist()
        for test, folds in dict(gauges=by_gauge, blocks=by_block).items():
            rng = np.random.default_rng(seed)
            nats, chance, guess, worst = hidden(fit, kind, folds, rng)
            base.setdefault(test, nats)
            row[test] = dict(
                all=summed_up(nats, chance),
                high=summed_up(nats, chance, high),
                gain=gain(nats, base[test], block, rng),
                gain_high=gain(nats[high], base[test][high], block[high], rng),
                off=float(np.sqrt(((guess - middle)[long] ** 2).mean())),
                worst=worst,  # what the draws of the dials are worth in the worst fold
            )
            maps[f"{name}_{test}"] = guess
        T, rng = jnp.asarray(fit.even(CONFIG["dials"])), np.random.default_rng(seed)
        if name == "land":
            maps["land_alone"] = net.land @ np.mean(each(lambda t: np.asarray(slopes(t, kind.model.sheet, kind.model.gust, P, net.votes)), T), 0)
        if name == "own":
            for where, X, rise in (("gauges", net.X, rises), ("cells", C, cell_rises)):
                draws = []
                for m, cov in each(lambda t: rain_wind(t, kind.model.sheet, kind.model.gust, P, net.votes, jnp.asarray(X)), T):
                    root = np.linalg.cholesky(np.asarray(cov))
                    draws.append(m + np.einsum("zcd,rzd->rzc", root, rng.normal(size=(CONFIG["each"], len(X), 2))))
                draws = np.concatenate(draws)
                maps[f"wind_{where}"] = draws.mean(0)
                maps[f"turn_{where}"] = draws
                # how sure we are of the way it blows: draws that point less than 90 degrees from their mean
                maps[f"firm_{where}"] = ((draws * draws.mean(0)).sum(-1) > 0).mean(0)
                maps[f"own_{where}_adds"] = told((draws * rise).sum(-1))
        if name in ("steep", "lift"):
            m, s = np.array(each(lambda t: worth_of(t, kind.model.sheet, kind.model.gust, P, net.votes), T)).T
            slope = (m[:, None] + s[:, None] * rng.normal(size=(len(T), CONFIG["each"]))).ravel()
            row["slope"] = told(slope).tolist()
            maps[f"{name}_cells"] = np.asarray(kind.cells(C, ground, cell_rises).F)[:, -1]
            maps[f"{name}_gauges_more"] = np.asarray(P.F)[:, -1]
        out[name] = row
        print(name, json.dumps(row), flush=True)

    # do the two winds point the same way?
    real = blown(net.X, net.X, *wind)
    draws = maps.pop("turn_gauges")
    maps.pop("turn_cells")
    along = (maps["wind_gauges"] * real).sum(1) / np.hypot(*maps["wind_gauges"].T) / np.hypot(*real.T)
    each_draw = (draws * real).sum(-1) / np.hypot(*np.moveaxis(draws, -1, 0)) / np.hypot(*real.T)
    maps |= dict(real_gauges=real, real_cells=blown(C, net.X, *wind), along=along, sure=(each_draw > 0).mean(0))
    turned = np.degrees(np.arccos(np.clip(along, -1, 1)))
    out = dict(
        models=out,
        gauges=n,
        years=int(np.isfinite(net.y).sum()),
        high=int(high.sum()),
        long=int(long.sum()),
        blocks=int(block.max() + 1),
        turned=dict(middle=float(np.median(turned)), below_45=float((turned < 45).mean()), below_90=float((turned < 90).mean())),
        lift=dict(gauges=np.quantile(maps["lift_gauges_more"], (0, 0.05, 0.5, 0.95, 1)).tolist(), speed=np.quantile(np.hypot(*real.T), (0.05, 0.5, 0.95)).tolist()),
    )
    (HERE / "fits/hillsides.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/hillsides.npz", **{k: np.asarray(v, "f4") for k, v in maps.items()})
    print(json.dumps({k: v for k, v in out.items() if k != "models"}))
