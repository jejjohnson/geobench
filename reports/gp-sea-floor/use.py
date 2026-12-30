"""What the runs of the search are good for: predicting other runs, other questions, and recorders that no run was compared with."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from fault import CONFIG as FAULT
from fault import EARTH, cut, magnitude, uplift
from misfit import (
    OWN,
    RECORDS,
    SLOWER,
    SPOTS,
    STEP,
    TIMES,
    WINDOWS,
    as_row,
    compare,
    seen,
)
from model import BACK, fit, predict
from ocean import HERE, film, simulate
from search import LEAST, MOST, scaled

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
unit = lambda source: (np.asarray(source) - LEAST) / (MOST - LEAST)
which = np.concatenate(
    [np.full(len(t), r) for r, t in enumerate(TIMES)]
)  # the recorder of each reading in a row


def emulator(X, y):
    """A function that predicts mean and standard deviation at places of the unit box, from runs X and their values y."""
    shift, spread, there = y.mean(), y.std(), jnp.ones(len(X), bool)
    z = jnp.asarray((y - shift) / spread)
    settings = fit(jnp.asarray(X), z, there)

    def at(new):
        mean, sd = predict(settings, jnp.asarray(X), z, there, jnp.asarray(new))
        return np.asarray(mean) * spread + shift, np.asarray(sd) * spread

    return at


def judged():
    """The emulator of every search, on runs all over the box and on runs around the best source."""
    with (
        np.load(HERE / "fits/race.npz") as race,
        np.load(HERE / "fits/tables.npz") as tables,
    ):
        places, said, rules = (
            race["place"].astype(float),
            race["said"][..., 0],
            [str(r) for r in race["rule"]],
        )
        tests = {
            k: (unit(tables[f"{k}_source"]), tables[f"{k}_said"][:, 0])
            for k in ("everywhere", "top")
        }
    out = {}
    for rule in CONFIG["judged"]:
        k = rules.index(rule)
        parts = {name: [] for name in tests}
        for X, y in zip(places[:, k], said[:, k], strict=True):
            ask = emulator(X, y)
            for name, (new, truth) in tests.items():
                mean, sd = ask(new)
                parts[name].append((mean - truth, sd))
        out[rule] = {
            name: dict(
                rmse=float(np.sqrt(np.mean([e**2 for e, _ in rows]))),
                inside=float(np.mean([np.abs(e) < 1.6449 * s for e, s in rows])),
            )
            for name, rows in parts.items()
        }
        print(rule, out[rule], flush=True)
    return out


@jax.jit
def without(waves, left_out):
    """The share that a run misses if one recorder does not count, the slip, and how much slower the waves are."""

    def one(slower):
        x, y = (
            jnp.where(jnp.asarray(which) == left_out, 0.0, row)
            for row in (as_row(waves, slower), OWN)
        )
        slip = jnp.maximum(x @ y / (x @ x + 1e-9), 0.0)
        return jnp.sqrt(((y - slip * x) ** 2).sum() / (y @ y)), slip

    shares, slips = jax.vmap(one)(SLOWER)
    k = shares.argmin()
    return jnp.array([shares[k], slips[k], SLOWER[k]])


def again(rng):
    """The best source for all recorders, and without each of them, from the same runs: those of one search, and of the table around its end."""
    with (
        np.load(HERE / "fits/race.npz") as race,
        np.load(HERE / "fits/tables.npz") as tables,
    ):
        k = [str(r) for r in race["rule"]].index("improvement")
        sources = np.concatenate(
            [scaled(race["place"][0, k].astype(float)), tables["top_source"]]
        )
    waves = [simulate(s, "near", SPOTS).astype(float) for s in sources]
    near, rows = unit(sources), []
    for left_out in range(-1, len(SPOTS)):
        said = np.stack([without(w, left_out) for w in waves])
        ask, at = emulator(near, said[:, 0]), near[said[:, 0].argmin()]
        for width in CONFIG["narrower"]:  # the minimum of the emulator
            tries = np.clip(
                np.r_[[at], at + width * rng.normal(size=(CONFIG["tries"], 4))], 0, 1
            )
            at = tries[ask(tries)[0].argmin()]
        source = scaled(at)
        share, slip, slower = np.asarray(
            without(simulate(source, "near", SPOTS).astype(float), left_out)
        )
        rows.append(
            dict(
                without=None if left_out < 0 else list(WINDOWS)[left_out],
                source=source.tolist(),
                corners=corners(source),
                guess=float(ask(at[None])[0][0]),
                share=float(share),
                slip=float(slip),
                slower=float(slower),
                magnitude=float(magnitude(source, slip)),
            )
        )
        print(
            {
                k: np.round(v, 3).tolist()
                for k, v in rows[-1].items()
                if k not in ("without", "corners")
            },
            rows[-1]["without"],
            flush=True,
        )
    return rows


def ahead(rows):
    """The first wave at recorders that no run was compared with, measured and predicted by every source of `again`."""
    names = [str(n) for n in CONFIG["hidden"]]
    spots = tuple(RECORDS[n]["place"] for n in names)
    out = {n: dict(window=CONFIG["hidden"][int(n)], runs=[]) for n in names}
    for row in rows:
        waves = np.asarray(simulate(row["source"], "far", spots), float)
        for n, wave in zip(names, waves.T, strict=True):
            hours, height = seen(n, out[n]["window"])
            guess = (
                100
                * row["slip"]
                * np.interp(
                    hours / (1 + row["slower"]), np.arange(len(wave)) * STEP, wave
                )
            )
            out[n] |= dict(
                hours=hours.round(4).tolist(), measured=height.round(2).tolist()
            )
            out[n]["runs"].append((guess).round(3).tolist())
    for n, one in out.items():
        rise = lambda h: float(np.max(h) - np.mean(h[: CONFIG["before"]]))
        peak = lambda h: one["hours"][int(np.argmax(h))]
        said = [rise(r) for r in one["runs"]]
        one |= dict(
            place=RECORDS[n]["place"],
            rise=rise(one["measured"]),
            said=said,
            late=60 * (peak(one["measured"]) - peak(one["runs"][0])),
        )
        print(
            n,
            "measured",
            round(one["rise"], 1),
            "cm, run",
            round(said[0], 1),
            "from",
            round(min(said), 1),
            "to",
            round(max(said), 1),
            "; minutes late",
            round(one["late"]),
        )
    return out


def corners(source):
    """Latitude and longitude of the corners of a rectangle on the fault, seen from above."""
    middle, near, far, length = (float(v) for v in cut(source))
    flat, strike, (lat0, lon0) = (
        np.cos(np.radians(FAULT["dip"])),
        np.radians(FAULT["strike"]),
        FAULT["hypocentre"],
    )
    out = []
    for along, down in (
        (middle - length / 2, near),
        (middle + length / 2, near),
        (middle + length / 2, far),
        (middle - length / 2, far),
    ):
        across = down * flat - FAULT["offshore"]
        east, north = (
            along * np.sin(strike) + across * np.cos(strike),
            along * np.cos(strike) - across * np.sin(strike),
        )
        lat = lat0 + np.degrees(north / EARTH)
        out.append(
            [
                lat,
                lon0 + np.degrees(east / EARTH / np.cos(np.radians((lat + lat0) / 2))),
            ]
        )
    return out


def small():
    """The settings of the emulators in the two figures with a table of runs: along the trench, and along and across it."""
    out = {}
    with np.load(HERE / "fits/tables.npz") as tables:
        for name, step in CONFIG["small"].items():
            X, y = (
                unit(tables[f"{name}_source"])[::step],
                tables[f"{name}_said"][::step, 0],
            )
            there = jnp.ones(len(X), bool)
            s = BACK(fit(jnp.asarray(X), jnp.asarray((y - y.mean()) / y.std()), there))
            out[name] = dict(
                length=(np.exp(s["length"]) * (MOST - LEAST)).tolist(),
                size=float(np.exp(s["size"]) * y.std()),
                mean=float(y.mean() + s["mean"] * y.std()),
                runs=len(X),
            )
    return out


if __name__ == "__main__":
    good = judged()
    rows = again(np.random.default_rng(CONFIG["seed"]))
    (HERE / "fits/use.json").write_text(
        json.dumps(dict(judged=good, small=small(), again=rows, ahead=ahead(rows)))
    )
    best, first = rows[0], CONFIG["first"]
    frames = np.arange(*CONFIG["frames"])
    pictures, lat, lon = film(best["source"], "near", frames, CONFIG["thin"])
    waves = np.stack(
        [np.asarray(simulate(s, "near", SPOTS)) for s in (first, best["source"])]
    )
    said = np.stack([np.asarray(compare(jnp.asarray(w, float))) for w in waves])
    (south, north), (west, east), step = CONFIG["close"].values()
    here = (
        np.arange(south, north, step) + step / 2,
        np.arange(west, east, step) + step / 2,
    )
    np.savez_compressed(
        HERE / "fits/film.npz",
        up=best["slip"]
        * np.asarray(
            uplift(best["source"], here[0][:, None], here[1][None]), np.float32
        ),
        minutes=frames,
        level=(100 * best["slip"] * pictures).astype(np.float32),
        lat=lat,
        lon=lon,
        waves=waves,
        said=said,
        sources=np.array([first, best["source"]]),
    )
