"""The numbers of tutorial 32.4: the maps of what the ground lets out, how far two maps
of the same source are apart, and what each source adds at the stations."""

import json

import jax.numpy as jnp
import numpy as np
from air import AREA, DAY, HERE, ROWS, carry, day_of, load
from burn import MONTHS
from planet import PPB, SECONDS, floor_of, landed, maps, save

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LONG = np.bincount(MONTHS)  # days of each month


def tg(field):
    """kg/s in each month as Tg, added up over the globe."""
    return field.sum((-2, -1)) * LONG * DAY * 1e-9


def year(field):
    """The mean of the twelve months, each with its days   [kg/s]."""
    return np.einsum("...mrc,m->...rc", field, LONG / 365)


def source(names):
    """Some maps, added up; the wetlands as the mean of their models."""
    each = [maps(n) for n in names]
    return sum(f.mean(0) if f.ndim == 4 else f for f in each)


def apart(a, b):
    """How different two maps of a source are: their totals, and the share of it that
    you'd have to carry somewhere else if the totals were the same."""
    a, b = year(a), year(b)
    move = np.abs(a / a.sum() - b / b.sum()).sum() / 2
    return dict(
        totals=[float(v.sum() * SECONDS * 1e-9) for v in (a, b)],
        move=float(move),
        alike=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
    )


def adds_up(sources):
    """Some sources for some days, each with its own dye and all with one: how far the
    sum of the dyes is from the one near the ground, as a share of it."""
    air, days = load(), CONFIG["adds_up"]["days"]
    each = [year(sources[k]) for k in CONFIG["adds_up"]["sources"]]
    more = np.zeros((len(each) + 1, 29, 46, 72))
    more[:, 0] = [*each, sum(each)]
    more = jnp.asarray(more * PPB, jnp.float32)
    x = 0 * more
    for d in range(days):
        x, _ = carry(x, day_of(air, d, jnp.float32), more, 0 * more)
    ground = np.asarray(x, float)[:, 0]
    return rms(ground[:-1].sum(0) - ground[-1]) / rms(ground[-1])


def main():
    mass = load(mended=False).mass[:-1].mean(0)
    tall = np.load(HERE / "data/winds.npz")["high"].astype(float).mean(0)
    sources = {k: source(v) for k, v in CONFIG["sources"].items()}
    rivals = {k: (source(a), source(b)) for k, (a, b) in CONFIG["rivals"].items()}
    swamps = maps("wetlands")
    lpj = maps("wetlands_lpj")

    runs = {k: np.load(HERE / f"fits/{k}.npz") for k in ("sectors", "rivals", "whole")}
    gas = {
        str(n): runs[k]["means"][:, g].astype(float)
        for k in ("sectors", "rivals")
        for g, n in enumerate(runs[k]["names"])
    }
    whole = runs["whole"]["means"][:, 0].astype(float)

    table = landed("ch4", CONFIG["years"])
    sites, at, seen = [], [], []
    for site, here in table.groupby(level=0):
        if len(here) < CONFIG["fewest"]:
            continue
        lat, lon, high = here[["lat", "lon", "high"]].iloc[0]
        sites.append(dict(site=site, lat=lat, lon=lon, high=high))
        at.append(floor_of(lat, lon, high, tall, mass))
        by = here.groupby("month")["value"].mean().reindex(range(1, 13))
        seen.append(by.to_numpy())
    layer, row, column = np.array(at).T
    read = lambda f: f[:, layer, row, column].T  # (station, month)
    seen = np.array(seen)
    model = read(whole)
    parts = {k: read(v) for k, v in gas.items()}

    # what another map would change at the stations, next to what is unexplained there
    swaps = {
        k: read(gas[new]) - read(gas[old]) for k, (old, new) in CONFIG["swaps"].items()
    }
    each = np.array([parts[f"wetlands_{m}"] for m in range(len(swamps))])
    shape = lambda v: np.nanmean(v, 1) - np.nanmean(v)
    # the stations that don't stand next to sources that our boxes blur
    far = np.array([s["site"] not in CONFIG["next_door"] for s in sites])
    save(
        "emission_maps",
        dict(
            lat=ROWS,
            names=list(sources),
            # g of methane from each m2 in a year
            maps={k: year(v) * SECONDS * 1e3 / AREA for k, v in sources.items()},
            months={k: tg(v) / LONG * 365 for k, v in sources.items()},
            totals={k: float(tg(v).sum()) for k, v in sources.items()},
            rivals={k: apart(a, b) for k, (a, b) in rivals.items()},
            rival_maps={
                k: (year(b) - year(a)) * SECONDS * 1e3 / AREA
                for k, (a, b) in rivals.items()
            },
            swamps=dict(
                months=np.array([tg(m) for m in [*swamps, lpj]]) / LONG * 365,
                totals=[float(tg(m).sum()) for m in [*swamps, lpj]],
                move=[apart(swamps.mean(0), m)["move"] for m in [*swamps, lpj]],
            ),
            sites=sites,
            parts={k: parts[k] for k in CONFIG["tags"]},
            near=near(sources),
            adds_up=adds_up(sources),
            pixels=json.loads((HERE / "data/pixels.json").read_text()),
            seen=seen,
            model=model,
            shape=dict(seen=shape(seen), model=shape(model)),
            swaps={
                k: dict(
                    mean=v.mean(1),
                    size=rms(shape(v)),
                    swing=rms(v - v.mean(1, keepdims=True)),
                )
                for k, v in swaps.items()
            },
            swamp_spread=np.std(each.mean(2), 0),
            swamp_size=float(np.sqrt((np.var([shape(e) for e in each], 0)).mean())),
            miss=rms(shape(seen) - shape(model)),
            far=dict(
                miss=rms(shape(seen[far]) - shape(model[far])),
                swaps={k: rms(shape(v[far])) for k, v in swaps.items()},
            ),
        ),
    )


def near(sources):
    """How few boxes hold half of each source."""
    out = {}
    for name, field in sources.items():
        line = np.sort(year(field).ravel())[::-1].cumsum()
        out[name] = int((line < line[-1] / 2).sum() + 1)
    return out


if __name__ == "__main__":
    main()
