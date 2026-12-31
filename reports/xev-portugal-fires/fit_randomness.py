"""Are the fires of a summer thrown at random? Ripley's K against the even map and the map of the other summers, for tutorial 21.1.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_randomness
"""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from fires import HERE, SIDE, Land, gain
from pyrox_xtreme.point_processes.primitives import raster_set_covariance, ripleys_k

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
R = np.linspace(*CONFIG["distances"])
RINGS = np.array(CONFIG["rings"])


class Pairs:
    """K of patterns in the window."""

    def __init__(self, land):
        inside = land.raster(land.area) >= CONFIG["inside"] * SIDE**2
        self.gamma = raster_set_covariance(inside, SIDE)
        self.volume = float(self.gamma(jnp.zeros(2)))

    @partial(jax.jit, static_argnums=0)
    def _k(self, places, intensity):
        return ripleys_k(
            places,
            jnp.ones(len(places), bool),
            jnp.asarray(R),
            self.gamma,
            intensity=intensity,
        )

    def k(self, places, intensity=None):
        """K at the distances R, against an even rate or a given one."""
        n = len(places)
        even = np.full(n, np.sqrt(n * (n - 1)) / self.volume)
        return np.asarray(self._k(places, even if intensity is None else intensity))


def lifted(k):
    """L(r) - r: zero for a random pattern   [km]."""
    return np.sqrt(k / np.pi) - R


def ring(k):
    """g: the pairs in rings of the width of a step, against a random pattern, at the outer ends R[1:].

    Pairs at one and the same place are in K, but not in the first ring.
    """
    return np.diff(k, axis=-1) / (np.pi * np.diff(R**2))


def rings(k):
    """g in the wider rings."""
    at = np.array([np.interp(RINGS, R, row) for row in np.atleast_2d(k)])
    return np.diff(at) / (np.pi * np.diff(RINGS**2))


class Null:
    """What L(r) - r does for patterns made without any clumping of their own."""

    def __init__(self, ks):
        lines = lifted(np.asarray(ks))[:, 1:]
        self.mean, self.sd = lines.mean(0), lines.std(0, ddof=1)
        self.tops = np.sort(self.far(lines))
        self.limit = float(np.quantile(self.tops, 1 - CONFIG["alarm"]))

    def far(self, lines):
        """The largest distance from the mean, in standard deviations, over all r."""
        return np.max(np.abs(lines - self.mean) / self.sd, axis=-1)

    def test(self, k):
        """The largest distance of a pattern, and the chance of one as large."""
        far = self.far(lifted(k)[1:])
        return float(far), float((1 + (self.tops >= far).sum()) / (1 + len(self.tops)))

    def band(self):
        """The band that a whole curve stays in, 95 times in 100."""
        return self.mean - self.limit * self.sd, self.mean + self.limit * self.sd


def clumped(land, density, n, rng):
    """Parents from a density, each with some children around it: `n` children on average."""
    c = CONFIG["clumps"]
    parents = land.scatter(density, rng.poisson(n / c["children"]), rng)
    many = rng.poisson(c["children"], len(parents))
    places = np.repeat(parents, many, 0)
    places = places + rng.normal(0, c["spread"], places.shape)
    inside = np.abs(places - land.middle[land.cell(places)]).max(1) <= SIDE / 2
    return places[inside]


def same_day(fires, rng):
    """For pairs of fires in rings: the share that started within a day, and with shuffled dates."""
    places, days = fires[["x", "y"]].to_numpy(), fires.when.to_numpy()
    away = np.hypot(*(places[:, None] - places[None]).transpose(2, 0, 1))
    i, j = np.triu_indices(len(places), 1)
    away = away[i, j]
    which = np.searchsorted(CONFIG["near"], away, side="left")  # 0 is the same place
    count = np.bincount(which, minlength=len(CONFIG["near"]) + 1)

    def share(when):
        soon = np.abs(when[i] - when[j]) < np.timedelta64(CONFIG["soon"], "h")
        return (np.bincount(which, soon, len(count)) / count)[:-1]

    shuffled = np.array(
        [share(rng.permutation(days)) for _ in range(CONFIG["shuffles"])]
    )
    return dict(
        pairs=count[:-1].tolist(),
        share=rounded(share(days), 4),
        shuffled=rounded(np.quantile(shuffled, CONFIG["quantiles"], axis=0), 4),
    )


if __name__ == "__main__":
    land, rng = Land(), np.random.default_rng(CONFIG["seed"])
    pairs = Pairs(land)
    area = land.area.sum()
    years = np.unique(land.fires.year)
    counts = {int(y): land.counts(land.fires[land.fires.year == y]) for y in years}
    total = sum(counts.values())
    year = CONFIG["year"]

    # how wide should the bumps of the map be? Each summer but ours, from the others
    before = [y for y in counts if y != year]
    widths = {}
    for km in CONFIG["widths"]:
        gains = [
            gain(land.smooth(total - counts[year] - counts[y], km), counts[y], land)
            for y in before
        ]
        widths[km] = float(np.mean(gains))
    width = max(widths, key=widths.get)
    print("width", width, widths)

    fires = land.fires[land.fires.year == year]
    places = fires[["x", "y"]].to_numpy()
    n = len(places)
    even = np.full(len(land.area), 1 / area)
    past = land.smooth(total - counts[year], width)
    print(n, "fires; gain of the map on them:", gain(past, counts[year], land))

    seen = pairs.k(places)
    maps = dict(even=even, past=past)
    made = {
        name: np.array(
            [pairs.k(land.scatter(m, n, rng)) for _ in range(CONFIG["patterns"])]
        )
        for name, m in maps.items()
    }
    nulls = {name: Null(k) for name, k in made.items()}

    # the map from the fires themselves explains what it was made of
    itself = {}
    for km in CONFIG["own_widths"]:
        own = land.smooth(counts[year], km)
        null = Null(
            [pairs.k(land.scatter(own, n, rng)) for _ in range(CONFIG["own_patterns"])]
        )
        itself[km] = dict(
            zip(("far", "chance"), null.test(seen), strict=True),
            limit=null.limit,
            mean=rounded(null.mean, 3),
        )

    # the other way to put a map in: weights in K itself
    weighted = {}
    for km in CONFIG["own_widths"]:
        rate = n * land.smooth(total - counts[year], km)[fires.cell]
        weighted[km] = dict(
            lifted=rounded(lifted(pairs.k(places, rate)), 3),
            land=float((1 / rate).sum() / area),
        )

    # fires at one and the same place
    spot = fires.groupby(["x", "y"]).cell.transform("size").to_numpy()
    first = ~fires.duplicated(["x", "y"]).to_numpy()
    alone = pairs.k(places[first])
    again = Null(
        [
            pairs.k(land.scatter(past, int(first.sum()), rng))
            for _ in range(CONFIG["own_patterns"])
        ]
    )

    # every summer against the map of the others
    summers = {}
    for y in counts:
        where = land.fires.loc[land.fires.year == y, ["x", "y"]].to_numpy()
        m = land.smooth(total - counts[y], width)
        expected = np.mean(
            [
                rings(pairs.k(land.scatter(m, len(where), rng)))[0]
                for _ in range(CONFIG["few_patterns"])
            ],
            0,
        )
        found = rings(pairs.k(where))[0]
        summers[y] = dict(
            fires=len(where), even=rounded(found, 3), past=rounded(found / expected, 3)
        )

    # patterns whose recipe we know
    kinds = dict(
        random=lambda: land.scatter(even, rng.poisson(n), rng),
        country=lambda: land.scatter(past, rng.poisson(n), rng),
        clumps=lambda: clumped(land, even, n, rng),
        both=lambda: clumped(land, past, n, rng),
    )
    alarms, examples = {}, {}
    for kind, make in kinds.items():
        patterns = [make() for _ in range(CONFIG["tests"])]
        ks = [pairs.k(p) for p in patterns]
        alarms[kind] = {
            name: int(sum(null.test(k)[1] <= CONFIG["alarm"] for k in ks))
            for name, null in nulls.items()
        }
        examples[kind] = dict(
            places=rounded(patterns[0], 1), lifted=rounded(lifted(ks[0]), 3)
        )
    print(alarms)

    def summary(null, k):
        far, chance = null.test(k)
        return dict(
            mean=rounded(null.mean, 3),
            band=rounded(null.band(), 3),
            limit=null.limit,
            far=far,
            chance=chance,
        )

    at = [int(np.argmin(np.abs(R - r))) for r in CONFIG["quoted"]]
    out = dict(
        year=year,
        fires=n,
        area=float(area),
        summers=int(len(years)),
        others=int(sum(c.sum() for y, c in counts.items() if y != year)),
        width=width,
        widths=[[km, round(v, 4)] for km, v in widths.items()],
        gain=gain(past, counts[year], land),
        r=rounded(R, 2),
        k=rounded(seen, 2),
        lifted=rounded(lifted(seen), 3),
        g=rounded(ring(seen), 3),
        nulls={
            name: summary(null, seen)
            | dict(
                g=rounded(np.quantile(ring(made[name]), CONFIG["quantiles"], axis=0), 3)
            )
            for name, null in nulls.items()
        },
        quoted=[
            dict(
                r=float(R[i]),
                seen=float(lifted(seen)[i]),
                even=float(nulls["even"].mean[i - 1]),
                past=float(nulls["past"].mean[i - 1]),
                near=float(n / area * seen[i]),
                random=float(n / area * np.pi * R[i] ** 2),
                country=float(n / area * made["past"].mean(0)[i]),
            )
            for i in at
        ],
        rings=dict(
            edges=CONFIG["rings"],
            seen=rounded(rings(seen)[0], 3),
            past=rounded(rings(made["past"]).mean(0), 3),
            past_range=rounded(
                np.quantile(rings(made["past"]), CONFIG["quantiles"][::2], axis=0), 3
            ),
        ),
        itself=itself,
        weighted=weighted,
        spots=dict(
            shared=int((spot > 1).sum()),
            places=int(first.sum()),
            largest=int(spot.max()),
            rekindled=int(fires.rekindled.sum()),
            rekindled_shared=int(fires.rekindled[spot > 1].sum()),
            lifted=rounded(lifted(alone), 3),
            **summary(again, alone),
        ),
        same_day=same_day(fires, rng),
        by_summer=summers,
        alarms=alarms,
        tests=CONFIG["tests"],
        examples=examples,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/randomness.json").write_text(json.dumps(out))
    for key in (
        "quoted",
        "rings",
        "itself",
        "spots",
        "same_day",
        "by_summer",
        "alarms",
    ):
        print(
            key,
            {k: v for k, v in out[key].items() if k not in ("lifted", "mean", "band")}
            if isinstance(out[key], dict)
            else out[key],
        )
    print(
        {name: (v["far"], v["limit"], v["chance"]) for name, v in out["nulls"].items()},
        {k: v["land"] for k, v in weighted.items()},
    )
