"""The fits to the yearly maxima. Writes `fits/fit.json` (what the page says) and `fits/draws.npz` (what the figures draw)."""

import json

import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import summary
from pyrox_xtreme.primitives import gev_cdf, gev_icdf, gev_return_level, gev_survival
from scipy.stats import kendalltau
from seville import HERE, Grid, load, nuts, quantiles

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T, ENDS = (
    float(CONFIG["period"]),
    (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2),
)
names = ("location", "scale", "shape")


def three(v):
    """Median, and the two ends of the interval."""
    return [float(q) for q in np.quantile(v, ENDS)]


def told(draws):
    flat = [draws[k].reshape(-1) for k in names]
    return dict(
        **{k: three(v) for k, v in zip(names, flat, strict=True)},
        level=three(gev_return_level(T, *flat)),
        limited=float((flat[2] < 0).mean()),
    )


if __name__ == "__main__":
    months, top, later = load()
    years, y = top.index.to_numpy(), top.highest.to_numpy()
    draws, lost = nuts(y)
    mu, sigma, xi = flat = [draws[k].reshape(-1) for k in names]
    record = float(y.max())
    exceed = np.asarray(gev_survival(record, *flat))
    level = np.asarray(gev_return_level(T, *flat))
    chains = summary(draws, group_by_chain=True)
    out = dict(
        all=told(draws),
        divergences=lost,
        r_hat=max(float(v["r_hat"]) for v in chains.values()),
        n_eff=min(float(v["n_eff"]) for v in chains.values()),
    )
    out["record"] = dict(
        value=record,
        period=three(1 / np.maximum(exceed, 1e-300)),
        below=float((level < record).mean()),
        chance=float(exceed.mean()),
    )
    out["levels"] = {
        str(t): three(gev_return_level(float(t), *flat)) for t in CONFIG["periods"]
    }
    ends = np.where(xi < 0, mu - sigma / np.minimum(xi, -1e-12), np.inf)
    out["limit"] = [
        None if not np.isfinite(q) else float(q)
        for q in np.quantile(ends, ENDS, method="nearest")
    ]
    # one law for a later year, with what we don't know averaged over: the level with a chance of 1/T
    z = np.linspace(*CONFIG["averaged_over"][:2], int(CONFIG["averaged_over"][2]))
    out["averaged"] = float(
        np.interp(
            -1 / T, -np.array([np.asarray(gev_survival(v, *flat)).mean() for v in z]), z
        )
    )

    # the same record, treated in other ways
    alone, _ = nuts(top.alone.to_numpy())
    out["june_left_out"] = told(alone)
    first = years <= CONFIG["halves"]
    out["halves"] = [told(nuts(y[part])[0]) for part in (first, ~first)]
    decades = (years - years.mean()) / 10
    moving, off = nuts(y, decades)
    out["moving"] = dict(
        slope=three(moving["slope"]),
        rising=float((moving["slope"] > 0).mean()),
        divergences=off,
    )
    out["moving"]["levels"] = {
        str(year): told(
            {
                **moving,
                "location": moving["location"]
                + moving["slope"] * (year - years.mean()) / 10,
            }
        )["level"]
        for year in (int(years[0]), int(years[-1]))
    }
    test = kendalltau(years, y)
    out["kendall"] = dict(
        tau=float(test.statistic),
        p=float(test.pvalue),
        line=float(10 * np.polyfit(years, y, 1)[0]),
    )

    # year by year, on a grid
    grid, growing = Grid(**CONFIG["grid"]), []
    levels = np.asarray(
        gev_return_level(
            T,
            jnp.asarray(grid.location),
            jnp.asarray(grid.scale),
            jnp.asarray(grid.shape),
        )
    )
    total = np.zeros(len(levels))
    for year, value in zip(years, y, strict=True):
        total = total + grid.each(value)
        if year >= CONFIG["first_end"]:
            growing.append(
                [int(year), *quantiles(levels, grid.weights(total), ENDS).tolist()]
            )
    out["growing"] = growing
    w = grid.weights(total)
    out["grid"] = dict(
        **{k: quantiles(getattr(grid, k), w, ENDS).tolist() for k in names},
        level=quantiles(levels, w, ENDS).tolist(),
        corner=float(
            np.exp(
                Grid(**CONFIG["corner"]["grid"]).mass(y, CONFIG["corner"]["below"])
                - grid.mass(y)
            )
        ),
    )

    # the check: each maximum against its fitted place, and what chance does to records of this length
    best = [float(np.median(v)) for v in flat]
    rank = (np.arange(1, len(y) + 1) - 0.5) / len(y)
    rng = np.random.default_rng(CONFIG["seed"])
    made = np.sort(
        np.asarray(
            gev_icdf(jnp.asarray(rng.uniform(size=(CONFIG["chance"], len(y)))), *best)
        ),
        1,
    )
    out["best"] = best
    out["check"] = dict(
        fitted=np.asarray(gev_icdf(jnp.asarray(rank), *best)).tolist(),
        low=np.quantile(made, ENDS[1], 0).tolist(),
        high=np.quantile(made, ENDS[2], 0).tolist(),
    )
    seen = np.sort(y)
    out["check"]["outside"] = int(
        ((seen < out["check"]["low"]) | (seen > out["check"]["high"])).sum()
    )
    out["later"] = [
        dict(
            year=int(k),
            value=float(v.highest),
            day=str(v.day.date()),
            days=int(v.days),
            above=float(1 - np.asarray(gev_cdf(float(v.highest), *flat)).mean()),
        )
        for k, v in later.iterrows()
    ]
    both = months.highest.notna() & ~months.filled & months.noaa.notna()
    gap = (months.highest - months.noaa)[both].abs()
    out["agree"] = dict(
        months=int(both.sum()),
        largest=float(gap[months.noaa_days[both] >= 28].max()),
        same=int((gap < 0.05).sum()),
        missing=[str(m)[:7] for m in months.index[months.filled]],
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    some = np.random.default_rng(CONFIG["seed"]).choice(
        len(mu), CONFIG["kept"], replace=False
    )
    np.savez_compressed(
        HERE / "fits/draws.npz", location=mu[some], scale=sigma[some], shape=xi[some]
    )
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("growing", "check")}, indent=1
        )
    )
    print(growing[0], growing[16], growing[-1], out["check"]["outside"])
