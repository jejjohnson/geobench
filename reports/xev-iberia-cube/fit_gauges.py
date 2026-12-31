"""The numbers of tutorial 23.4: the wettest day at a gauge and in the cell of the reanalysis above it, and three ways to get from one to the other."""

import json

import numpy as np
import pandas as pd
from beside import at_points, gauge_years, numbers, tops
from cube import FIRST, HERE, cube
from every import OWN, table, weights
from every import draw as from_table
from fields import ball, draw, learn, sheet
from fit_covariates import features
from network import apart, coastal, level, told
from rain import judged, votes_of
from together import days as station_days
from together import redraw
from together import stations as daily_stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELDS = HERE.parent / "xev-spatial-fields/data"
LAND = ["height", "valley", "sea", "trees"]


def model(era5, land, field):
    """The priors: what the reanalysis says about a number helps that number, and the land helps the first two."""
    a, b = CONFIG["reach"] if era5 else (), CONFIG["land"]
    n = len(LAND) if land else 0
    own = [[a[0], 0.0], [0.0, a[1]], [0.0, 0.0]] if era5 else [[], [], []]
    reach = [[*o, *[r] * n] for o, r in zip(own, (*b, 0.0), strict=True)]
    return sheet("rain", [field] * 3, reach, alone=[1, 1, 1])


def design(v, land, middle, era5, use_land):
    """What the means of the fields may use at some places: the numbers of the reanalysis there, from their mean over the stations that teach, and the land."""
    parts = [np.ones(len(v))]
    if era5:
        parts += [v[:, 0] - middle[0], v[:, 1] - middle[1]]
    if use_land:
        parts += [land[k] for k in LAND]
    return np.stack(parts, 1)


MODELS = {  # does it know the reanalysis, the land, and the other gauges?
    "factor": (True, False, 0),
    "map": (False, True, 1),
    "pattern": (True, False, 1),
    "both": (True, True, 1),
}


def summed(nats, chance, some=slice(None)):
    n, c = nats[some], chance[some]
    seen = ~np.isnan(n)  # a year without a record; a record that no draw allows stays, with minus infinity
    return dict(years=int(seen.sum()), nats=float(n[seen].mean()), passed={str(r): float(100 * (c[seen] < r).mean()) for r in CONFIG["rare"]}, count={str(r): int((c[seen] < r).sum()) for r in CONFIG["rare"]})


def ratio(cell, gauge):
    """What the cell keeps of the gauge's wettest day, in the years that the gauge has: (gauge,)."""
    there = np.isfinite(gauge)
    return np.where(there, cell, 0).sum(1) / np.where(there, gauge, 0).sum(1)


def city():
    """Valencia: both records in the same years, their laws, and whether they mean the same day."""
    when, x = station_days("rain")
    gauge = pd.Series(x[:, daily_stations().index.get_loc(CONFIG["city"])], when)
    lat, lon = CONFIG["cell"]
    cell = cube("morning").morning.sel(latitude=lat, longitude=lon).to_series()
    whole = gauge.notna().groupby(gauge.index.year).mean() >= CONFIG["read"]
    years = whole.index[whole]
    a, b = (s[s.index.year.isin(years)] for s in (gauge, cell))
    da, db = (s.groupby(s.index.year).idxmax() for s in (a, b))
    pair = np.stack([a[da].to_numpy(), b[db].to_numpy()])  # (2, year)
    fits = table(pair)
    v = from_table(fits, weights(fits.evidence + OWN), CONFIG["seed"])
    curves = np.stack([told(level(v, T)) for T in CONFIG["periods"]], 1)
    near = lambda s, d: float(s[(s.index >= d - pd.Timedelta(days=CONFIG["same"])) & (s.index <= d + pd.Timedelta(days=CONFIG["same"]))].max())
    wet = (a >= CONFIG["wet"]) | (b >= CONFIG["wet"])
    return dict(
        years=years.tolist(), gauge=pair[0].tolist(), cell=pair[1].tolist(),
        cell_on_day=[near(b, d) for d in da], gauge_on_day=[near(a, d) for d in db],
        same=float((np.abs((da - db).dt.days) <= CONFIG["same"]).mean()),
        curves=curves.tolist(), shape=[told(v[:, i, 2]).tolist() for i in (0, 1)],
        rank=float(pd.Series(pair[0]).corr(pd.Series(pair[1]), method="spearman")),
        totals=[float(a.sum() / len(years)), float(b.sum() / len(years))],
        wet=[float((a >= CONFIG["wet"]).groupby(a.index.year).sum().mean()), float((b >= CONFIG["wet"]).groupby(b.index.year).sum().mean())],
        daily=float(a[wet].corr(b[wet], method="spearman")),
    )


if __name__ == "__main__":
    where, y, new, more = gauge_years()
    every = tops()  # the wettest day of each year at every point of the box
    maps = numbers(every)
    of = lambda w: at_points(every, w.lat, w.lon).T  # (gauge, year)
    here, there = of(where), of(new)
    v, u = (np.stack([at_points(every[0].copy(data=maps[..., k]), w.lat, w.lon) for k in range(3)], 1) for w in (where, new))
    middle = v.mean(0)
    land = pd.read_csv(FIELDS / "iberia_land.csv", index_col="station_id")
    known, asked = (features(land.loc[w.index], w.altitude) for w in (where, new))
    out = dict(gauges=[len(where), len(new)])

    # 1. the city
    out["city"] = city()

    # 2. what a cell keeps, gauge by gauge
    both = pd.concat([where, new])
    values, cells = np.concatenate([y, more]), np.concatenate([here, there])
    years = np.isfinite(values).sum(1)
    long = years >= CONFIG["whole"]
    kept = ratio(cells, values)
    near_sea = coastal(both)
    rng = np.random.default_rng(CONFIG["seed"])
    out["kept"] = {}
    for name, some in (("sea", near_sea), ("inland", ~near_sea)):
        pick = np.flatnonzero(some & long)
        t = np.where(np.isfinite(values), values, 0)
        c = np.where(np.isfinite(values), cells, 0)
        votes = redraw(CONFIG["seed"], CONFIG["redrawn"])  # whole years, the same ones for all gauges
        draws = (votes @ c[pick].T).sum(1) / (votes @ t[pick].T).sum(1)
        out["kept"][name] = dict(gauges=len(pick), ratio=[float(c[pick].sum() / t[pick].sum()), *told(draws)[1:].tolist()], spread=told(kept[pick]).tolist())

    # 3. from the cell to the gauge
    X, Z = ball(where.lat, where.lon), ball(new.lat, new.lon)
    votes_ = votes_of(y, seed=CONFIG["seed"])
    raw = table(there)
    said = from_table(raw, weights(raw.evidence + OWN), CONFIG["seed"])
    results = {"cell": (None, *judged(said, more))}
    scale = np.log(np.nansum(y) / np.where(np.isfinite(y), here, 0).sum())
    for name, (era5, use_land, field) in MODELS.items():
        fit = learn(votes_, X, model(era5, use_land, field), design(v, known, middle, era5, use_land), seed=CONFIG["seed"])
        G = design(u, asked, middle, era5, use_land)
        results[name] = (fit, *judged(draw(fit, Z, G, many=CONFIG["draws"], seed=CONFIG["seed"]), more))
        print(name, round(fit.evidence, 1), flush=True)
    # the map of a gauge that listens to the reanalysis, at the cells of tutorial 13.4
    grid = pd.DataFrame(np.genfromtxt(FIELDS / "iberia_cells.csv", delimiter=",", names=True))
    q = np.stack([at_points(every[0].copy(data=maps[..., k]), grid.lat, grid.lon) for k in range(3)], 1)
    G = design(q, features(grid, grid.height), middle, True, True)
    drawn = draw(results["both"][0], ball(grid.lat, grid.lon), G, many=CONFIG["draws"], seed=CONFIG["seed"])
    gauge_map = told(level(drawn, CONFIG["period"]))
    cell_map = level(q, CONFIG["period"])
    out["map"] = dict(lowest=float(gauge_map[:, 0].min()), highest=float(gauge_map[:, 0].max()), wide=told(gauge_map[:, 2] / gauge_map[:, 1]).tolist(), factor=told(gauge_map[:, 0] / cell_map).tolist())
    sea_new = coastal(new)
    base = results["map"][1]
    # some of the unseen gauges stand next to one that teaches
    far = apart(np.r_[new.lat, where.lat], np.r_[new.lon, where.lon])[: len(new), len(new) :].min(1) > CONFIG["next_to"]
    out["far"] = dict(gauges=int(far.sum()), years=int(np.isfinite(more[far]).sum()), gain={k: float(100 * np.nanmean((r[1] - base)[far])) for k, r in results.items()})
    out["models"] = {}
    for name, (fit, nats, chance) in results.items():
        gain = np.nanmean(nats - base, 0)  # of a year, the mean over its gauges
        weight = np.isfinite(more).sum(0)
        votes = redraw(CONFIG["seed"], CONFIG["redrawn"]) * weight
        many = (votes @ np.nan_to_num(gain)) / votes.sum(1)
        out["models"][name] = dict(
            all=summed(nats, chance), sea=summed(nats, chance, sea_new), inland=summed(nats, chance, ~sea_new),
            gain=[float(100 * np.average(np.nan_to_num(gain), weights=weight)), *(100 * told(many)[1:]).tolist()],
            **({} if fit is None else dict(evidence=fit.evidence, worth=fit.worth(), told=fit.told())),
        )
        print(name, out["models"][name]["gain"], out["models"][name]["all"], flush=True)

    # 4. the day of Turís
    town = new.name.str.contains(CONFIG["town"]).to_numpy()
    day = cube("morning", "window").sel(time=CONFIG["storm"])
    lat, lon = float(new.lat[town].iloc[0]), float(new.lon[town].iloc[0])
    box = day.sel(latitude=slice(lat - CONFIG["around"], lat + CONFIG["around"]), longitude=slice(lon - CONFIG["around"], lon + CONFIG["around"]))
    out["turis"] = dict(
        gauge=float(np.nanmax(more[town])), cell=float(at_points(day.morning, np.array([lat]), np.array([lon]))[0]),
        around=float(box.morning.max()), window=float(box.window.max()),
        year=float(there[town][0, int(CONFIG["storm"][:4]) - FIRST]), chance=float(results["both"][2][town][0, int(CONFIG["storm"][:4]) - FIRST]),
    )
    np.savez_compressed(HERE / "fits/gauges.npz", lat=both.lat, lon=both.lon, years=years, kept=kept, sea=near_sea, long=long, top=np.nanmean(values, 1), grid_lat=grid.lat, grid_lon=grid.lon, gauge_map=gauge_map, cell_map=cell_map)
    (HERE / "fits/gauges.json").write_text(json.dumps(out | dict(scale=float(np.exp(scale)))))
    print(json.dumps({k: v for k, v in out.items() if k not in ("city", "models")}, indent=None))
    print({k: v for k, v in out["city"].items() if k not in ("years", "gauge", "cell", "cell_on_day", "gauge_on_day")})
    print({k: v.get("told") for k, v in out["models"].items()})
