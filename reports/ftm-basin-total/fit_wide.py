"""The numbers of tutorial 29.3: what a basin does to a wide pixel, the quick formula, the
fit of a year of looks, what a fit on made worlds gives back, and the season."""

import json

import numpy as np
from fit_worlds import NEW_MEXICO, PERMIAN, sources, start
from spread import ranged
from wide import (
    AREA,
    COLUMNS,
    CONFIG as WIDE,
    DEGREE,
    HERE,
    LATS,
    LONS,
    SHAPE,
    Fit,
    inside,
    read_wind,
    slopes,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
REGIONS = dict(new_mexico=NEW_MEXICO, permian=PERMIAN)


def grid(values):
    """A map as rows from the north, rounded."""
    return np.round(np.reshape(values, SHAPE)[::-1], 2).tolist()


def totals(x):
    return {k: float(m @ x) for k, m in REGIONS.items()}


def mixed_wind():
    """The mean wind of the mixed layer over the wind at 100 m, from the days whose layers
    we have: a stretch, a turn to the left (degrees) and what is left, by hour (UTC)."""
    c = CONFIG["mixed"]
    with np.load(HERE / "data/layers.npz") as held:
        u, v, height = held["u"], held["v"], held["height"] / 9.80665
        level, time = held["level"], held["time"]
    with np.load(HERE / "data/winds.npz") as held:
        hour = time.astype("datetime64[h]").astype("i8")
        hour = hour - np.datetime64("2024-01-01T00", "h").astype("i8")
        near = held["u100"][hour] + 1j * held["v100"][hour]
        ground = held["pressure"][hour] / 100
        depth = held["depth"][hour].astype(float)
        on = np.ix_(
            range(len(hour)),
            np.flatnonzero(abs(held["lat"] - c["at"][0]) <= c["around"][0]),
            np.flatnonzero(abs(held["lon"] - c["at"][1]) <= c["around"][1]),
        )
    k = np.clip(np.searchsorted(level, ground) - 1, 0, len(level) - 2)
    part = np.log(ground / level[k]) / np.log(level[k + 1] / level[k])
    low, high = (np.take_along_axis(height, i[:, None], 1)[:, 0] for i in (k, k + 1))
    floor = low + part * (high - low)
    within = (height > floor[:, None] + c["lowest"]) & (
        height < (floor + depth)[:, None]
    )
    heavy = within * np.gradient(level)[None, :, None, None]
    count = within.sum(1)
    mean = (heavy * (u + 1j * v)).sum(1) / np.where(count > 0, heavy.sum(1), np.nan)
    out = []
    for h in np.unique(hour % 24):
        m = (hour % 24 == h)[:, None, None] & (count >= c["levels"])
        a, b = near[on][m[on]], mean[on][m[on]]
        ratio = (np.conj(a) * b).sum() / (abs(a) ** 2).sum()
        out.append(
            dict(
                hour=int(h),
                factor=abs(ratio),
                turn=np.degrees(np.angle(ratio)),
                left=np.sqrt((abs(b - ratio * a) ** 2).mean()),
                mean=abs(b).mean(),
                depth=np.median(depth[on][m[on]]),
            )
        )
    return out


def quick(table, fit):
    """The quick formula: the mean extra over an area against a ring around it, times the
    area's length, the wind and a constant. By region, and its parts."""
    wind, lat, lon = read_wind()
    out, c = {}, CONFIG["quick"]
    for name in REGIONS:
        south, north, west, east = WIDE["regions"][name]
        m = inside((south, north, west, east), table["lat"], table["lon"])
        r = c["ring"]
        around = ~m & inside(
            (south - r, north + r, west - r, east + r), table["lat"], table["lon"]
        )
        extra, speed = [], []
        high = table["methane"] - height_slope(table) * table["height"] / 1e3
        for k in range(fit.look.max() + 1):
            here = fit.look == k
            if (here & m).sum() >= c["inside"] and (here & around).sum() >= c["around"]:
                extra.append(high[here & m].mean() - high[here & around].mean())
                at = round(table["hour"][here][0])
                i = (lat >= south) & (lat <= north)
                j = (lon >= west) & (lon <= east)
                # the air of the last hours counts, not the moment of the look
                speed.append(abs(wind[at - c["hours"] : at + 1][:, i][:, :, j].mean()))
        tall, mid = north - south, np.cos(np.radians((south + north) / 2))
        area = (DEGREE * 1e3) ** 2 * tall * (east - west) * mid
        extra, speed = np.mean(extra), np.mean(speed)
        air = table["pressure"][m].mean() / 101325  # over that of a whole column
        mass = extra * air * WIDE["ppb"]
        out[name] = dict(
            extra=extra,
            speed=speed,
            air=air,
            length=np.sqrt(area) / 1e3,
            rate=mass * np.sqrt(area) * speed * 3.6 * c["constant"],
        )
    return out


def height_slope(table):
    """How much less methane a kilometre of ground takes out of the column, ppb."""
    look = np.unique(table["look"], return_inverse=True)[1]
    count = np.bincount(look)

    def lone(v):
        return v - (np.bincount(look, v) / count)[look]

    x, y = lone(table["height"] / 1e3), lone(table["methane"])
    return (x @ y) / (x @ x)


class Redrawn:
    """The fit on any number of copies of each look, from each look's own sums."""

    def __init__(self, fit, prior, loose):
        rest = fit.y - fit.slope @ prior
        both = [
            (fit.slope[m].T @ fit.slope[m], fit.slope[m].T @ rest[m])
            for m, _ in fit.bases
        ]
        self.h = np.stack([h.astype("f4") for h, _ in both]) / WIDE["noise"]["alike"]
        self.g = np.stack([g for _, g in both]) / WIDE["noise"]["alike"]
        self.prior, self.hold = prior, np.diag(1 / loose**2)

    def __call__(self, count):
        """Both regions' totals, if look k counts `count[k]` times."""
        on = np.flatnonzero(count)
        normal = np.tensordot(count[on].astype("f4"), self.h[on], 1) + self.hold
        x = self.prior + np.linalg.solve(normal, count @ self.g)
        return [NEW_MEXICO @ x, PERMIAN @ x]


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    with np.load(HERE / "fits/footprints.npz") as held:
        table = {k: held[k] for k in COLUMNS}
        half, day, two = (held[k].astype("f4") for k in ("half", "day", "two"))
        worlds = held["worlds"]
    maps, other = sources()
    prior, loose = start(maps, other)
    slope = slopes(table, day)
    fit = Fit(table, slope)
    x, _ = fit.field(prior, loose)
    looks = fit.look.max() + 1
    out = dict(
        looks=int(looks),
        cells=len(table["look"]),
        wind=mixed_wind(),
        answer=totals(x),
        prior=totals(prior),
        slope_height=height_slope(table),
    )

    # the year in one map: what each look has over its own background
    cell = table["cell"].astype(int)
    count = np.bincount(cell, minlength=AREA.size)
    plain = fit.y / fit.weight
    mean = np.bincount(cell, plain, AREA.size) / np.maximum(count, 1)
    left = np.bincount(cell, plain - (fit.slope @ x) / fit.weight, AREA.size)
    many = count >= 20
    out["maps"] = dict(
        lats=[LATS[-1], -WIDE["grid"]["step"]],
        lons=[LONS[0], WIDE["grid"]["step"]],
        mean=grid(np.where(many, mean, np.nan)),
        answer=grid(x),
        prior=grid(prior),
        left=grid(np.where(many, left / np.maximum(count, 1), np.nan)),
    )
    for m in out["maps"].values():
        if isinstance(m[0], list):
            m[:] = [[None if np.isnan(v) else v for v in row] for row in m]
    out["spread"] = dict(
        one=float((plain - fit.slope @ x / fit.weight).std()),
        basin=float((fit.slope @ (PERMIAN * x) / fit.weight).std()),
    )

    # whose gas is over New Mexico?
    over = inside(WIDE["regions"]["new_mexico"], table["lat"], table["lon"])
    lift = {k: float((slope[over] @ (m * x)).mean()) for k, m in REGIONS.items()}
    lift["all"] = float((slope[over] @ x).mean())
    over = inside(WIDE["regions"]["permian"], table["lat"], table["lon"])
    out["lift"] = dict(
        new_mexico=lift,
        permian=dict(
            permian=float((slope[over] @ (PERMIAN * x)).mean()),
            all=float((slope[over] @ x).mean()),
        ),
    )
    out["quick"] = quick(table, fit)

    # each look alone: one number that stretches the basin, with the gas from outside it
    # taken out as the whole fit has it
    inner = fit.y - fit.slope @ ((1 - PERMIAN) * x)
    h, g = fit.by_look((PERMIAN * x)[:, None], inner)
    h, g = h[:, 0, 0], g[:, 0]
    out["alone"] = dict(
        day=fit.month.tolist(),
        rate=(g / h * (PERMIAN @ x)).tolist(),
        weight=(h / h.max()).tolist(),
    )

    # the same fit with other choices
    def again(**k):
        f = k.pop("fit", fit)
        p, s = k.pop("start", (prior, loose))
        return totals(f.field(p, s, **k)[0])

    order = rng.permutation(looks)
    out["choices"] = dict(
        half_a=again(looks=order[: looks // 2]),
        half_b=again(looks=order[looks // 2 :]),
        flat=again(fit=Fit(table, slope, "flat")),
        plane=again(fit=Fit(table, slope, "plane")),
        bent=again(fit=Fit(table, slope, "bent")),
        half_day=again(fit=Fit(table, slopes(table, half))),
        two_days=again(fit=Fit(table, slopes(table, two))),
        low=again(start=start(maps, other, CONFIG["totals"][0])),
        high=again(start=start(maps, other, CONFIG["totals"][1])),
        epa=again(
            start=start({k: maps["epa"] for k in ("gas", "oil", "wells")}, other)
        ),
        gas=again(
            start=start({k: maps["gas"] for k in ("gas", "oil", "wells")}, other)
        ),
        oil=again(
            start=start({k: maps["oil"] for k in ("gas", "oil", "wells")}, other)
        ),
        wells=again(
            start=start({k: maps["wells"] for k in ("gas", "oil", "wells")}, other)
        ),
    )
    # and with one knob on a fixed map, as a lazy fit would
    out["knobs"] = {}
    rest = other / other.sum()
    for name, p in maps.items():
        h, g = fit.by_look(np.stack([p * NEW_MEXICO, p * (1 - NEW_MEXICO), rest], 1))
        b = np.linalg.solve(h.sum(0), g.sum(0))
        here = b[0] * (p @ NEW_MEXICO)
        out["knobs"][name] = dict(
            new_mexico=here, permian=here + b[1] * (p @ (1 - NEW_MEXICO))
        )

    # how far chance goes, and what the made worlds say about the truth
    again_on = Redrawn(fit, prior, loose)
    chance = np.ones(looks) / looks
    drawn = np.array(
        [again_on(rng.multinomial(looks, chance)) for _ in range(CONFIG["redraws"])]
    )
    out["redrawn"] = dict(new_mexico=ranged(drawn[:, 0]), permian=ranged(drawn[:, 1]))
    right, worlds = (worlds[(worlds[:, 0] > 0) == k] for k in (False, True))
    out["worlds"] = dict(count=len(worlds), winds=len(np.unique(worlds[:, 0])))
    for i, name in enumerate(REGIONS):
        truth, back = worlds[:, 1 + i], worlds[:, 3 + i]
        near = abs(back / out["answer"][name] - 1) < CONFIG["near"]
        out["worlds"][name] = dict(
            truth=np.round(truth, 1).tolist(),
            back=np.round(back, 1).tolist(),
            near=int(near.sum()),
            share=ranged(back / truth),
            # the same with a wind that the fit knows, and by wind
            right=ranged(right[:, 3 + i] / right[:, 1 + i]),
            by_wind=ranged(
                [
                    np.median((back / truth)[worlds[:, 0] == k])
                    for k in np.unique(worlds[:, 0])
                ]
            ),
            range=ranged(truth[near]),
        )
    shares = worlds[:, 1] / worlds[:, 2], worlds[:, 3] / worlds[:, 4]
    out["worlds"]["share_of_basin"] = [ranged(s) for s in shares]

    # the season, two months at a time, and the weeks of the published fits
    month = np.minimum(fit.month // 30.5, 11) // 2
    out["season"] = [
        dict(
            looks=int((month == k).sum()),
            **again(looks=np.flatnonzero(month == k)),
        )
        for k in range(6)
    ]
    # is the first half of the year really higher, or would any half do?
    early = (fit.month < 182).astype(float)
    splits = []
    for _ in range(CONFIG["splits"]):
        mixed = rng.permutation(early)
        splits.append(np.subtract(again_on(mixed), again_on(1 - mixed)))
    splits = np.abs(splits)
    halves = np.array([again_on(early), again_on(1 - early)])
    out["halves"] = dict(
        looks=[int(early.sum()), int(looks - early.sum())],
        new_mexico=halves[:, 0].tolist(),
        permian=halves[:, 1].tolist(),
        by_chance=np.quantile(splits, 0.95, axis=0).tolist(),
        beaten=(splits >= abs(halves[0] - halves[1])).sum(0).tolist(),
        splits=CONFIG["splits"],
    )
    first, last = CONFIG["weeks"]
    weeks = np.flatnonzero((fit.month >= first) & (fit.month < last))
    out["weeks"] = dict(looks=len(weeks), **again(looks=weeks), worlds={})
    for i, name in enumerate(REGIONS):
        truth, back = worlds[:, 1 + i], worlds[:, 5 + i]
        near = abs(back / out["weeks"][name] - 1) < CONFIG["near"]
        out["weeks"]["worlds"][name] = dict(
            share=ranged(back / truth), near=int(near.sum()), range=ranged(truth[near])
        )

    # one clear look, as it was seen
    clear = np.bincount(fit.look)
    lifted = np.array([(fit.slope[m] @ x).std() for m, _ in fit.bases])
    k = int(np.argmax(lifted * (clear > np.quantile(clear, 0.8))))
    m = fit.look == k
    at = round(table["hour"][m][0])
    wind, lat, lon = read_wind()
    row, column = abs(lat - 32).argmin(), abs(lon + 103).argmin()
    picture = np.full(AREA.size, np.nan)
    picture[cell[m]] = plain[m]
    model = np.full(AREA.size, np.nan)
    model[cell[m]] = (fit.slope[m] @ x) / fit.weight[m]
    w = wind[at, row, column]
    out["one"] = dict(
        day=str(np.datetime64("2024-01-01") + int(fit.month[k])),
        hour=float(table["time_of_day"][m][0]),
        wind=[float(w.real), float(w.imag)],
        seen=[[None if np.isnan(v) else v for v in r] for r in grid(picture)],
        model=[[None if np.isnan(v) else v for v in r] for r in grid(model)],
        rate=out["alone"]["rate"][k],
    )
    (HERE / "fits/wide.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
