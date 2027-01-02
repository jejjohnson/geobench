"""The numbers of tutorial 32.3: where and when methane burns, how long it lasts, and
the seasons at the stations."""

import numpy as np
from air import AREA, DAY, HERE, ROWS, load
from burn import MONTHS, lifetime, losses, monthly, speed, weather
from planet import PPB, SECONDS, floor_of, landed, maps, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LONG = np.bincount(MONTHS)  # days of each month


def eaten(x, loss, mass):
    """What goes in each box and month   [Tg]."""
    return x * mass * loss * (LONG * DAY)[:, None, None, None] / PPB * 1e-9


def rungs(field, high):
    """Add up over longitude, and share the layers out over even steps of height."""
    steps = np.arange(*CONFIG["rungs"]) * 1e3
    out = np.zeros((len(steps) - 1, field.shape[1]))
    zonal = field.sum(-1)
    for row in range(field.shape[1]):
        through = np.interp(
            steps, high[:, row], np.concatenate([[0], np.cumsum(zonal[:, row])])
        )
        out[:, row] = np.diff(through)
    return out


def swing(months, growth):
    """What the seasons add to the mean of a year. `growth` is how much the gas grows in
    a year anyway   [ppb]: a line of that slope is taken out first."""
    line = np.multiply.outer(growth, (np.arange(12) - 5.5) / 12)
    return months - months.mean(-1, keepdims=True) - line


def main():
    air = load()
    file = np.load(HERE / "data/winds.npz")
    tall = file["high"].astype(float).mean(0)
    mass = monthly(air.mass[:-1])
    warm, below = weather()
    oh, above = losses(warm, below)
    run = np.load(HERE / "fits/whole.npz")
    x = run["means"].astype(float)  # month, gas, layer, row, column
    whole = x[:, 0]
    gone = eaten(whole, oh, mass)
    up = eaten(whole, above, mass)
    soil = (maps("soils") * (LONG * DAY)[:, None, None]).sum() * 1e-9
    burden = (whole * mass).sum((1, 2, 3)).mean() / PPB * 1e-9
    total = gone.sum() + up.sum() + soil
    flat = np.broadcast_to(warm.mean(0), warm.shape)

    table = landed("ch4", CONFIG["years"])
    sites = list(table.index.get_level_values(0).unique())
    growth = np.diff(run["years"], axis=0)[-1]
    calm = np.load(HERE / "fits/calm.npz")
    x = np.concatenate([x, calm["means"].astype(float)], 1)
    growth = np.append(growth, np.diff(calm["years"], axis=0)[-1])
    names = [*run["names"], *calm["names"]]
    kept, seen, says = [], [], {str(k): [] for k in names}
    for site in sites:
        here = table.loc[site]
        months = here.groupby("month")["value"].mean()
        if len(months) < 12:
            continue
        lat, lon, high = here[["lat", "lon", "high"]].iloc[0]
        at = floor_of(lat, lon, high, tall, air.mass[:-1].mean(0))
        whole_years = {
            year: y.sort_values("month")["value"].to_numpy()
            for year, y in here.groupby("year")
            if len(y) == 12
        }
        if len(whole_years) < CONFIG["fewest"]:
            continue
        # the growth of each year from the means of the years around it
        years = np.array(list(whole_years.values()))
        years = swing(years, np.gradient(years.mean(1), list(whole_years)))
        kept.append(dict(site=site, lat=lat, lon=lon, high=high, years=len(years)))
        seen.append(np.array([np.mean(years, 0), np.std(years, 0)]))
        for g, name in enumerate(names):
            says[str(name)].append(swing(x[:, g, at[0], at[1], at[2]], growth[g]))
    seen = np.array(seen)
    far = [s for s in kept if s["lat"] >= CONFIG["north"]]
    says = {k: np.array(v) for k, v in says.items()}
    rms = lambda v: np.sqrt((v**2).mean(-1))
    save(
        "burn",
        dict(
            speed=dict(
                warm=np.arange(200, 311, 5),
                speed=speed(np.arange(200, 311, 5.0)) * 1e15,
            ),
            lat=ROWS,
            oh=monthly_zonal(maps("oh"), mass * below) / 1e5,
            rate=monthly_zonal(oh, mass * below) * SECONDS * 100,  # % a year
            eaten=np.array([rungs(g, tall.mean(-1)) for g in gone])
            / (LONG / 30)[:, None, None],
            rungs=CONFIG["rungs"],
            by_month=gone.sum((1, 2, 3)) / (LONG / 365),
            by_band=band(gone),
            budget=dict(oh=gone.sum(), above=up.sum(), soils=soil, burden=burden),
            lasts=dict(
                all=burden / total,
                oh=burden / gone.sum(),
                above=burden / up.sum(),
                soils=burden / soil,
                warmer=lifetime(whole, losses(warm + 1, below)[0], mass)
                / lifetime(whole, oh, mass),
                no_seasons=lifetime(whole, losses(flat, below)[0], mass),
            ),
            growth=growth,
            sites=kept,
            seen=seen,
            says=says,
            miss={k: rms(v - seen[:, 0]) for k, v in says.items()},
            size=rms(seen[:, 0]),
            lifts=lifts(far, tall, air.mass[:-1].mean(0)),
        ),
    )


def lifts(sites, tall, mass):
    """The season that each source gives the far north, as the mean over stations."""
    run = np.load(HERE / "fits/sectors.npz")
    growth = np.diff(run["years"], axis=0)[-1]
    at = [floor_of(s["lat"], s["lon"], s["high"], tall, mass) for s in sites]
    layer, row, column = np.array(at).T
    x = run["means"].astype(float)[:, :, layer, row, column].mean(-1).T  # source, month
    return {str(k): swing(x[g], growth[g]) for g, k in enumerate(run["names"])}


def monthly_zonal(field, mass):
    """A map a month as means along each row, by the weight of the air that counts."""
    return (field * mass).sum((1, 3)) / mass.sum((1, 3))


def band(gone):
    """The shares of the year's loss near the equator and on each side."""
    rows = gone.sum((0, 1, 3)) / gone.sum()
    return dict(
        tropics=rows[np.abs(ROWS) < 30].sum(),
        north=rows[ROWS >= 30].sum(),
        south=rows[ROWS <= -30].sum(),
        area=(AREA.sum(1)[np.abs(ROWS) < 30].sum() / AREA.sum()),
    )


if __name__ == "__main__":
    main()
