"""Fires with a size: the burned area as a mark that depends on the place, for tutorial 21.4.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_marks
"""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from fires import CONFIG as SHARED, HERE, Land, features, fit_rate, ranged, squares
from fit_covariates import with_level
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm
from pyrox_xtreme.primitives.gpd import gpd_log_prob, gpd_log_survival, gpd_mean
from scipy.optimize import minimize
from scipy.stats import spearmanr

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
NAMES = SHARED["features"]
LINE = CONFIG["line"]  # ha: a fire is large above it


# Each law is for sizes above the line. It takes the size, a level that may change from place to
# place, and one more number, and returns log f and log P(larger).
def exponential(m, level, _):
    scale = jnp.exp(level)
    return -(m - LINE) / scale - level, -(m - LINE) / scale


def lognormal(m, level, other):
    """A lognormal law cut at the line."""
    spread = jnp.exp(other)
    z, cut = (jnp.log(m) - level) / spread, (jnp.log(LINE) - level) / spread
    return norm.logpdf(z) - other - jnp.log(m) - log_ndtr(-cut), log_ndtr(
        -z
    ) - log_ndtr(-cut)


def pareto(m, level, other):
    """A generalised Pareto law with a positive shape."""
    law = m - LINE, jnp.exp(level), jnp.exp(other)
    return gpd_log_prob(*law), gpd_log_survival(*law)


def tapered(m, level, other):
    """A Pareto law that an exponential cuts off at a corner size: P = (line/m)^a exp((line - m)/corner)."""
    power, corner = jnp.exp(-level), jnp.exp(other)
    tail = -power * jnp.log(m / LINE) - (m - LINE) / corner
    return tail + jnp.log(power / m + 1 / corner), tail


LAWS = dict(
    exponential=exponential, lognormal=lognormal, pareto=pareto, tapered=tapered
)


@partial(jax.jit, static_argnames="name")
@partial(jax.value_and_grad, argnums=1)
def loss(name, q, m, Z, weight):
    """Minus the log posterior density of [level, other, slopes], with the normal priors of the settings."""
    prior = CONFIG["prior"]
    fit = jnp.sum(weight * LAWS[name](m, q[0] + Z @ q[2:], q[1])[0])
    return (
        -fit
        + 0.5 * jnp.sum((q[:2] / prior["level"]) ** 2)
        + 0.5 * jnp.sum((q[2:] / prior["slope"]) ** 2)
    )


def fit_law(name, m, Z, weight):
    """The best [level, other, slopes] of a law above the line; Z may have no columns."""
    start = np.r_[CONFIG["start"][name], np.zeros(Z.shape[1])]
    found = minimize(
        lambda q: [np.asarray(v, float) for v in loss(name, q, m, Z, weight)],
        start,
        jac=True,
        method="BFGS",
        options=dict(gtol=CONFIG["enough"]),
    )
    if np.abs(found.jac).max() > CONFIG["near_enough"]:
        raise RuntimeError(f"the search has not ended: {found.message}")
    return found.x


def fit_large(large, X, weight):
    """The chance that a fire passes the line: logistic, by Newton's method."""
    prior = CONFIG["prior"]
    beta, wide = (
        np.zeros(X.shape[1]),
        1 / np.r_[prior["level"], np.full(X.shape[1] - 1, prior["slope"])] ** 2,
    )
    for _ in range(SHARED["newton"]["steps"]):
        p = 1 / (1 + np.exp(-X @ beta))
        curve = (X.T * (weight * p * (1 - p))) @ X + np.diag(wide)
        step = np.linalg.solve(curve, X.T @ (weight * (large - p)) - wide * beta)
        beta = beta + step
        if np.abs(step).max() < SHARED["newton"]["enough"]:
            return beta, np.linalg.inv(curve)
    raise RuntimeError("the search has not ended")


class Sizes:
    """The law of a burned area, given the features: small or large, and then how large."""

    def __init__(self, name, m, Z, weight=None):
        """`weight` says how often each fire counts, once if it's left out."""
        self.name, large = name, m > LINE
        weight = np.ones(len(m)) if weight is None else weight
        self.chance = fit_large(large, with_level(Z), weight)[0]
        self.numbers = fit_law(name, m[large], Z[large], weight[large])
        self.small = float(
            np.average(m[~large], weights=weight[~large])
        )  # a mean is all that's needed below the line
        self.grid = np.geomspace(LINE, *CONFIG["grid"])

    def p(self, Z):
        return 1 / (1 + np.exp(-with_level(Z) @ self.chance))

    def level(self, Z):
        return self.numbers[0] + Z @ self.numbers[2:]

    def tail(self, Z, m):
        """P(size > m) for a large fire."""
        return np.exp(
            np.asarray(
                LAWS[self.name](
                    jnp.asarray(m), jnp.asarray(self.level(Z)), self.numbers[1]
                )[1]
            )
        )

    def log_score(self, m, Z):
        """Nats of each fire: passing the line, and the density above it."""
        p, large = self.p(Z), m > LINE
        above = np.asarray(
            LAWS[self.name](
                jnp.asarray(m), jnp.asarray(self.level(Z)), self.numbers[1]
            )[0]
        )
        return np.where(large, np.log(p), np.log1p(-p)), np.where(large, above, 0.0)

    def mean(self, Z):
        """The mean burned area   [ha]. Infinite for a Pareto law with a shape of 1 or more."""
        level = self.level(Z)
        if self.name == "pareto":
            above = LINE + np.asarray(
                gpd_mean(jnp.exp(level), jnp.exp(self.numbers[1]))
            )
        else:
            tail = np.exp(
                np.asarray(
                    LAWS[self.name](
                        self.grid[:, None], jnp.asarray(level)[None], self.numbers[1]
                    )[1]
                )
            )
            above = LINE + np.trapezoid(tail, self.grid, axis=0)
        p = self.p(Z)
        return p * above + (1 - p) * self.small

    def draw(self, Z, rng, many):
        """Sizes for each row, `many` times; the mean of the small ones for a fire under the line."""
        tails = np.asarray(
            LAWS[self.name](
                jnp.asarray(self.grid)[None],
                jnp.asarray(self.level(Z))[:, None],
                self.numbers[1],
            )[1]
        )
        u = np.log(rng.random((len(Z), many)))
        m = np.exp(
            [
                np.interp(-v, -t, np.log(self.grid))
                for v, t in zip(u, tails, strict=True)
            ]
        )
        return np.where(rng.random(m.shape) < self.p(Z)[:, None], m, self.small).T


def together(fires, rng):
    """Are neighbours alike in size? The correlation of the logarithms, by distance, within each summer."""
    edges = np.array(CONFIG["near"])
    days = CONFIG["days"]

    def sums(shuffled):
        top, many = np.zeros((2, len(edges) - 1)), np.zeros((2, len(edges) - 1))
        for _, f in fires.groupby("year"):
            z = f.left.to_numpy()
            z = (z - z.mean()) / z.std()
            if shuffled:
                z = rng.permutation(z)
            where, day = f[["x", "y"]].to_numpy(), f.when.to_numpy()
            i, j = np.triu_indices(len(f), 1)
            away = np.hypot(*(where[i] - where[j]).T)
            keep = away < edges[-1]
            i, j, k = (
                i[keep],
                j[keep],
                np.searchsorted(edges, away[keep], side="right") - 1,
            )
            soon = np.abs(day[i] - day[j]) < np.timedelta64(24 * days, "h")
            for r, pick in enumerate((soon, ~soon)):
                top[r] += np.bincount(k[pick], (z[i] * z[j])[pick], len(edges) - 1)
                many[r] += np.bincount(k[pick], minlength=len(edges) - 1)
        return top / many, many

    seen, many = sums(False)
    chance = np.quantile(
        [sums(True)[0] for _ in range(CONFIG["shuffles"])], CONFIG["quantiles"], axis=0
    )
    return dict(
        edges=edges.tolist(),
        soon=dict(
            seen=rounded(seen[0], 4),
            chance=rounded(chance[:, 0], 4),
            pairs=many[0].astype(int).tolist(),
        ),
        later=dict(
            seen=rounded(seen[1], 4),
            chance=rounded(chance[:, 1], 4),
            pairs=many[1].astype(int).tolist(),
        ),
    )


if __name__ == "__main__":
    land, rng = Land(), np.random.default_rng(CONFIG["seed"])
    Z = features(land.table, land)[0]
    fires, area = land.fires, land.area
    m, year, cell = fires.area.to_numpy(), fires.year.to_numpy(), fires.cell.to_numpy()
    learn = (year >= CONFIG["train"][0]) & (year <= CONFIG["train"][1])
    none = Z[:, :0]
    ends = CONFIG["quantiles"]

    # the record
    order = np.sort(m)[::-1]
    share = np.cumsum(order) / order.sum()
    record = dict(
        fires=len(m),
        area=float(m.sum()),
        quantiles={q: float(np.quantile(m, q)) for q in CONFIG["parts"]},
        top={q: float(share[max(int(q * len(m)) - 1, 0)]) for q in CONFIG["tops"]},
        half=int(np.searchsorted(share, 0.5)) + 1,
        above={int(a): int((m > a).sum()) for a in CONFIG["above"]},
        exact=int((m == 1).sum()),
        largest=float(m.max()),
    )
    print(record)

    # which law, and do the features help? Fitted to ten summers, scored on five
    hidden = ~learn
    square = squares(land.middle, CONFIG["block"])[cell[hidden]]
    n = np.bincount(square)
    again = [rng.integers(0, len(n), len(n)) for _ in range(CONFIG["redraws"])]

    def over(v, w=None):
        """The mean of `v` for a fire, or for a large one, with the squares drawn again."""
        return ranged(
            np.bincount(square, v, len(n)),
            n if w is None else np.bincount(square, w, len(n)),
            again,
            ends,
        )

    models, tails, scores = {}, {}, {}
    big = (m[hidden] > LINE).astype(float)
    for name in LAWS:
        for form, columns in dict(one=none, places=Z).items():
            x = columns[cell]
            law = models[name, form] = Sizes(name, m[learn], x[learn])
            tails[name, form] = law.log_score(m[hidden], x[hidden])
    base = tails["exponential", "one"][1]
    for name in LAWS:
        scores[name] = {
            form: over(tails[name, form][1] - base, big) for form in ("one", "places")
        }
        scores[name]["gain"] = over(
            tails[name, "places"][1] - tails[name, "one"][1], big
        )
        scores[name]["numbers"] = {
            form: rounded(models[name, form].numbers, 4) for form in ("one", "places")
        }
        scores[name]["expected"] = {
            form: {
                int(a): float(
                    (
                        models[name, form].p(
                            (none if form == "one" else Z)[cell[hidden]]
                        )
                        * models[name, form].tail(
                            (none if form == "one" else Z)[cell[hidden]], float(a)
                        )
                    ).sum()
                )
                for a in CONFIG["above"]
            }
            for form in ("one", "places")
        }
        print(name, scores[name])
    passing = dict(
        gain=over(tails["tapered", "places"][0] - tails["tapered", "one"][0]),
        found={int(a): int((m[hidden] > a).sum()) for a in CONFIG["above"]},
        fires=int(hidden.sum()),
        large=int(big.sum()),
    )
    print(passing)
    # the law for the rest is chosen without the hidden summers
    early, late = learn & (year <= CONFIG["choose"]), learn & (year > CONFIG["choose"])
    chosen = {
        name: float(
            np.sum(
                Sizes(name, m[early], Z[cell[early]]).log_score(m[late], Z[cell[late]])[
                    1
                ]
            )
            / (m[late] > LINE).sum()
        )
        for name in LAWS
    }
    pick = max(chosen, key=chosen.get)
    print(chosen)
    law = models[pick, "places"]
    print("the law:", pick)

    # how sure are the slopes? whole summers again, and whole squares
    summers = np.unique(year[learn])
    rows = {y: np.flatnonzero(year == y) for y in summers}
    sd = {}
    for way, group in dict(
        summers=year[learn] - summers[0],
        squares=squares(land.middle, CONFIG["block"])[cell[learn]],
    ).items():
        many = []
        for _ in range(CONFIG["refits"]):
            weight = np.bincount(
                rng.integers(0, group.max() + 1, group.max() + 1),
                minlength=group.max() + 1,
            )
            s = Sizes(pick, m[learn], Z[cell[learn]], weight[group].astype(float))
            many.append(np.r_[s.chance, s.numbers])
        sd[way] = np.std(many, 0, ddof=1)
    curve = fit_large(
        m[learn] > LINE, with_level(Z[cell[learn]]), np.ones(learn.sum())
    )[1]
    slopes = dict(
        chance=rounded(law.chance[1:], 4),
        chance_fit=rounded(np.sqrt(np.diag(curve))[1:], 4),
        chance_sd={k: rounded(v[1 : len(NAMES) + 1], 4) for k, v in sd.items()},
        size=rounded(law.numbers[2:], 4),
        size_sd={k: rounded(v[-len(NAMES) :], 4) for k, v in sd.items()},
    )
    print(slopes)

    # sizes along a feature
    ways = {}
    for k, name in enumerate(NAMES):
        z = Z[cell, k]
        which = np.minimum(
            (np.argsort(np.argsort(z, kind="stable")) * CONFIG["bins"]) // len(z),
            CONFIG["bins"] - 1,
        )
        raw = (
            dict(people=land.table.people / area, steep=land.table.rough)
            .get(name, land.table.get(name))
            .to_numpy()[cell]
        )
        fitted_p = law.p(Z[cell])
        ways[name] = dict(
            at=[float(np.median(raw[which == b])) for b in range(CONFIG["bins"])],
            large=[float((m[which == b] > LINE).mean()) for b in range(CONFIG["bins"])],
            fitted=[float(fitted_p[which == b].mean()) for b in range(CONFIG["bins"])],
            mean=[float(m[which == b].mean()) for b in range(CONFIG["bins"])],
            middle=[float(np.median(m[which == b])) for b in range(CONFIG["bins"])],
        )
    print({k: rounded(v["large"], 3) for k, v in ways.items()})

    # two maps from the ten summers: fires, and hectares
    years = len(summers)
    train = land.counts(fires[learn])
    burned = np.bincount(cell[learn], m[learn], len(area))
    X = with_level(Z)
    rate = np.exp(X @ fit_rate(X, train, area * years)[0])
    size = law.mean(Z)
    maps = dict(fires=rate, area=rate * size) | {
        "past fires": land.smooth(train, CONFIG["width"]),
        "past fires, sizes": land.smooth(train, CONFIG["width"]) * size,
        "past area": land.smooth(burned, CONFIG["width"]),
        "past area, wide": land.smooth(burned, CONFIG["wide"]),
    }
    test_years = np.unique(year[hidden])
    lost = {
        y: np.bincount(cell[year == y], m[year == y], len(area)) for y in test_years
    }
    came = {y: land.counts(fires[year == y]) for y in test_years}

    def caught(density, what):
        """The share that falls on the part of the land with the highest values."""
        o = np.argsort(-density, kind="stable")
        inside = o[np.cumsum(area[o]) <= CONFIG["guard"] * area.sum()]
        return [float(what[y][inside].sum() / what[y].sum()) for y in test_years] + [
            float(
                sum(what[y][inside].sum() for y in test_years)
                / sum(what[y].sum() for y in test_years)
            )
        ]

    guard = {
        k: dict(fires=rounded(caught(v, came), 4), area=rounded(caught(v, lost), 4))
        for k, v in maps.items()
    }
    for k, v in guard.items():
        print(k, v)
    box = squares(land.middle, CONFIG["boxes"])
    b_fires, b_area, b_land = (
        np.bincount(box, land.counts()),
        np.bincount(box, np.bincount(cell, m, len(area))),
        np.bincount(box, area),
    )
    logs = np.bincount(box, np.bincount(cell, np.log(m), len(area)))
    enough = b_fires >= CONFIG["least"]
    link = spearmanr(
        (b_fires / b_land)[enough], (logs / np.maximum(b_fires, 1))[enough]
    ).statistic
    top = lambda v: set(np.argsort(-v / b_land)[: int(len(v) * CONFIG["guard"])])
    boxes = dict(
        many=len(b_land),
        link=float(link),
        overlap=len(top(b_fires) & top(b_area)) / len(top(b_area)),
        fires_there=float(b_fires[list(top(b_fires))].sum() / b_fires.sum()),
        area_there=float(b_area[list(top(b_fires))].sum() / b_area.sum()),
    )
    print(boxes)

    # the sum of each summer from the others, when we're told how many fires came and where
    everyone = np.unique(year)
    alone = {y: Sizes(pick, m[year == y], none[cell[year == y]]) for y in everyone}
    sums, by_summer = {}, {}
    for y in everyone:
        its = year == y
        z, plains = Z[cell[its]], none[cell[its]]
        others = [w for w in everyone if w != y]
        drawn = dict(
            one=Sizes(pick, m[~its], none[cell[~its]])
            .draw(plains, rng, CONFIG["draws"])
            .sum(1),
            places=Sizes(pick, m[~its], Z[cell[~its]])
            .draw(z, rng, CONFIG["draws"])
            .sum(1),
            # a summer has a level of its own: take the whole law from one of the others
            summers=np.concatenate(
                [
                    alone[w].draw(plains, rng, CONFIG["draws"] // len(others)).sum(1)
                    for w in others
                ]
            ),
        )
        by_summer[int(y)] = dict(
            fires=int(its.sum()),
            area=float(m[its].sum()),
            large=float((m[its] > LINE).mean()),
            mean=float(m[its].mean()),
        )
        sums[int(y)] = {
            k: rounded(np.quantile(v, [ends[0], 0.5, ends[1]]), 0)
            for k, v in drawn.items()
        }
    inside = {
        k: int(sum(v[k][0] <= by_summer[y]["area"] <= v[k][2] for y, v in sums.items()))
        for k in ("one", "places", "summers")
    }
    print(inside)
    print(sums)
    print(by_summer)

    left = np.log(m) - np.log(m).mean()
    alike = together(fires.assign(left=left), rng)
    print(alike)

    curve_at = np.geomspace(LINE, CONFIG["grid"][0], CONFIG["points"])
    out = dict(
        line=LINE,
        record=record,
        summers=[int(len(summers)), int(len(test_years))],
        train=int(learn.sum()),
        scores=scores,
        passing=passing,
        law=pick,
        chosen=chosen,
        names=NAMES,
        slopes=slopes,
        curves={
            name: dict(
                m=rounded(curve_at, 1),
                tail=[
                    float(f"{v:.4g}")
                    for v in models[name, "one"].tail(
                        np.zeros((len(curve_at), 0)), curve_at
                    )
                    * models[name, "one"].p(none[:1])[0]
                ],
            )
            for name in LAWS
        },
        ways=ways,
        guard=guard,
        guarded=CONFIG["guard"],
        test_years=[int(y) for y in test_years],
        boxes=boxes,
        sums=sums,
        inside=inside,
        by_summer=by_summer,
        alike=alike,
    )
    (HERE / "fits/marks.json").write_text(json.dumps(out))
    np.savez(HERE / "fits/marks.npz", rate=rate, size=size)
