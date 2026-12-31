"""Tutorial 9.2: how much hotter, and how much wetter, the warming made the same rare day. Madrid, every cell of Iberia, and AEMET's stations. Writes `fits/intensity.json` and `fits/intensity.npz`."""

import json
from functools import partial

import jax
import numpy as np
import pandas as pd
from climates import HERE, ends, ratio
from laws import ENDS, both, chance, factor, level, posterior, posteriors, shift, three
from maps import YEARS, cell_of, heat, hottest, warming
from rain import daily
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = read_settings(HERE.parent / "xev-iberia-drivers/fit_warming.py")["prior"]
KEY = jax.random.PRNGKey(CONFIG["seed"])
MANY, BEFORE = len(YEARS), CONFIG["before"]
EARLY = CONFIG["split"] > YEARS


def moved(height, v, now, other, law=shift):
    """What an event of the climate `now` would have been in the other climate, equally rare there: F₀⁻¹(F₁(z)), for each draw. The shape has no part in it."""
    if law is factor:
        return height * np.exp(v[:, 1] * (other - now))
    slope = v[:, 1]
    stretch = np.exp(v[:, 3] * (other - now)) if law is both else 1.0
    return v[:, 0] + slope * other + stretch * (height - v[:, 0] - slope * now)


def madrid(y, x):
    """The hottest day of the record and milder ones, with two laws: how hot they would have been without the warming, and in warmer worlds."""
    i = int(y.argmax())
    now, top = x[i], y[i]
    out = dict(year=int(YEARS[i]), height=float(top), warming=float(now))
    curve = np.geomspace(*CONFIG["curve"][:2], CONFIG["curve"][2])
    fits = dict(
        page=(shift, np.ones(MANY)),
        without=(shift, (np.arange(MANY) != i).astype(float)),
        then=(shift, (np.arange(MANY) <= i).astype(float)),
        both=(both, np.ones(MANY)),
    )
    for name, (law, seen) in fits.items():
        v, worth = posterior(
            KEY, y, x[:, None], seen, prior=PRIOR, law=law, many=CONFIG["draws"]
        )
        v = np.asarray(v)

        def change(often, v=v, law=law):
            return level(often, v, [now], law) - level(often, v, [BEFORE], law)

        out[name] = dict(
            worth=float(worth),
            numbers=three(v),
            events=[
                dict(
                    height=float(z),
                    before=three(moved(z, v, now, BEFORE, law)),
                    change=three(z - moved(z, v, now, BEFORE, law)),
                    ratio=ends(ratio(*(chance(z, v, [w], law) for w in (now, BEFORE)))),
                )
                for z in (*CONFIG["asked"], top)
            ],
            periods={str(t): three(change(t)) for t in CONFIG["periods"]},
            curve=[three(change(t)) for t in curve],
            worlds={
                str(w): three(moved(top, v, now, w, law)) for w in CONFIG["worlds"]
            },
            kept=v[: CONFIG["kept"]].tolist(),
        )
    return out


def record(tops, kind, many):
    """The maxima of the stations as (station, year), NaN where a year is not whole."""
    table = tops[tops.kind == kind].pivot(
        index="station_id", columns="year", values="top"
    )
    table = table.reindex(columns=YEARS)
    if len(table) > many:
        raise RuntimeError("more records than stations")
    return table


def fits_of(y, x, law, prior, seen=None):
    """A posterior for each record (record, year), with NaN for a year that is not known. Rain in units of the mean of the years that are seen."""
    seen = np.isfinite(y) if seen is None else np.isfinite(y) & seen
    unit = np.ones(len(y))
    if law is factor:
        unit = np.nanmean(np.where(seen, y, np.nan), 1)
    full = np.where(seen, y / unit[:, None], prior["centre"])
    n = len(y)
    v, worth = posteriors(
        jax.random.split(KEY, n),
        full,
        np.broadcast_to(x[:, None], (n, MANY, 1)),
        seen.astype(float),
        prior=prior,
        law=law,
        many=CONFIG["map_draws"],
    )
    return np.asarray(v), float(np.min(worth)), unit


def changes(v, x, law):
    """How much the warming until the last year moved a rare day: degrees, or per cent."""
    by = v[:, :, 1] * (x[-1] - BEFORE)
    by = 100 * np.expm1(by) if law is factor else by
    return np.quantile(by, ENDS, axis=1).T


def said_early(y, x, law, prior):
    """From the years before the split: the change of the mean maximum after it, and how it came. Degrees, or per cent of the mean of the early years."""
    v, worth, unit = fits_of(y, x, law, prior, EARLY)
    rng = np.random.default_rng(CONFIG["seed"])
    rows = []
    for u, tops, one in zip(v, y / unit[:, None], unit, strict=True):
        loc, scale, shape = (
            np.asarray(p) for p in jax.vmap(lambda a: law(a, x[:, None]))(u)
        )
        late = ~EARLY & np.isfinite(tops)
        # the law's own mean of each year; the mean of the years that came has the noise of so many draws
        c = -shape[:, None]
        mean = genextreme.mean(c, loc=loc, scale=scale)
        made = genextreme.rvs(
            c, loc=loc[:, late], scale=scale[:, late], random_state=rng
        ).mean(1)
        first = mean[:, EARLY & np.isfinite(tops)].mean(1)
        start = tops[EARLY & np.isfinite(tops)].mean()
        times = 100 if law is factor else 1
        low, high = np.quantile(made, ENDS[1:])
        came = tops[late].mean()
        rows.append(
            [
                times * np.median(mean[:, late].mean(1) - first),
                times * (came - start),
                float(low <= came <= high),
                one,
            ]
        )
    return np.array(rows), worth


def judged(rows):
    """How well the changes were foreseen, against saying that nothing changes."""
    said, came, held = rows[:, 0], rows[:, 1], rows[:, 2]
    size = lambda e: float(np.sqrt((e**2).mean()))
    return dict(
        said=float(said.mean()),
        came=float(came.mean()),
        off=size(said - came),
        off_nothing=size(came),
        off_same=size(said.mean() - came),
        held=float(held.mean()),
        together=float(np.corrcoef(said, came)[0, 1]),
    )


def together(y, x, law):
    """One number for many records: the mean over the stations of each year, a line through it, and its range from years drawn again."""
    mean = np.nanmean(y, 1, keepdims=True)
    by_year = np.nanmean(100 * (y / mean - 1) if law is factor else y - mean, 0)
    slope = lambda i: np.polyfit(x[i], by_year[i], 1)[0]
    rng = np.random.default_rng(CONFIG["seed"])
    again = [slope(rng.integers(0, MANY, MANY)) for _ in range(CONFIG["resampled"])]
    low, high = np.quantile(again, ENDS[1:])
    return dict(
        slope=[float(slope(np.arange(MANY))), float(low), float(high)],
        by_year=by_year.tolist(),
    )


if __name__ == "__main__":
    x = warming()
    hot = hottest(*heat()).T
    wet = hottest(*daily()).T
    out = dict(x=x.tolist(), madrid=madrid(hot[cell_of(CONFIG["place"])], x))
    worth = [r["worth"] for r in out["madrid"].values() if isinstance(r, dict)]

    stations = pd.read_csv(HERE / "data/stations.csv", dtype=dict(station_id=str))
    stations = stations.set_index("station_id")
    tops = pd.read_csv(HERE / "data/tops.csv", dtype=dict(station_id=str))
    cube = {}
    for kind, cells, law, prior in (
        ("heat", hot, shift, PRIOR),
        ("rain", wet, factor, CONFIG["rain_prior"]),
    ):
        table = record(tops, kind, len(stations))
        own = stations.loc[table.index]
        y = table.to_numpy()
        # the nearest cell of a station, in the years that the station has
        same = np.where(np.isfinite(y), cells[own.cell], np.nan)
        out[kind] = dict(names=list(own.name))
        run = partial(fits_of, x=x, law=law, prior=prior)
        for name, z in (("cells", cells), ("stations", y), ("same", same)):
            v, w, _ = run(z)
            worth.append(w)
            found = changes(v, x, law)
            # per degree of the globe
            by = v[:, :, 1]
            by = 100 * np.expm1(by) if law is factor else by
            cube[f"{kind}_{name}"] = found
            out[kind][name] = dict(
                change=np.quantile(found[:, 0], ENDS).tolist(),
                up=float((found[:, 1] > 0).mean()),
                down=float((found[:, 2] < 0).mean()),
                by_degree=np.quantile(np.median(by, 1), ENDS).tolist(),
                width=float(np.median(found[:, 2] - found[:, 1])),
            )
            if name == "stations":
                kept = v
            rows, w = said_early(z, x, law, prior)
            worth.append(w)
            cube[f"{kind}_{name}_early"] = rows
            out[kind][name]["test"] = judged(rows)
            if name != "cells":
                out[kind][name]["together"] = together(z, x, law)
        share = same / y
        out[kind]["share"] = [
            float(np.nanmedian(share[:, (first <= YEARS) & (first + 10 > YEARS)]))
            for first in range(YEARS[0], YEARS[-1], 10)
        ]
        out[kind]["pairs"] = dict(
            cell=own.cell.tolist(), lat=own.lat.tolist(), lon=own.lon.tolist()
        )
        if kind == "rain":
            i = list(table.index).index(CONFIG["station"])
            v, unit, z = kept[i], np.nanmean(y[i]), CONFIG["rain_event"]
            before = moved(z, v, x[-1], BEFORE, factor)
            p1, p0 = (chance(z / unit, v, [w], factor) for w in (x[-1], BEFORE))
            out["one_station"] = dict(
                name=own.name.iloc[i],
                height=z,
                change=three(100 * (z / before - 1)),
                before=three(before),
                ratio=ends(ratio(p1, p0)),
                period=ends(1 / p1),
            )
    print("worth", np.round(worth))
    if min(worth) < CONFIG["least"]:
        raise RuntimeError(f"some draws are worth too few: {worth}")
    (HERE / "fits/intensity.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/intensity.npz", **cube)
    for k, r in out["madrid"].items():
        print(
            k,
            {a: b for a, b in r.items() if a not in ("curve", "kept")}
            if isinstance(r, dict)
            else r,
        )
    for kind in ("heat", "rain"):
        for k, r in out[kind].items():
            if k not in ("pairs", "names"):
                print(
                    kind,
                    k,
                    {
                        a: (
                            {c: d for c, d in b.items() if c != "by_year"}
                            if isinstance(b, dict)
                            else b
                        )
                        for a, b in r.items()
                    }
                    if isinstance(r, dict)
                    else r,
                )
    print(out["one_station"])
