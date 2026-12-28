"""The speed along the line through twelve years, from all readings: writes `fits/map.npz` and `fits/map.json`.

The map and its error bar on a grid of 1 km by 5 days, and 200 fields drawn from q for the answers with error bars.
"""

import json

import numpy as np
from model import (
    HERE,
    SPAN,
    YEAR,
    factors,
    features,
    grid,
    load,
    predict,
    saved_settings,
    solve,
    summarise,
)
from scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FINAL = CONFIG["final"]  # km and days between two places of Z
DRAWS = CONFIG["draws"]  # fields


def drawn(settings, Z, L_B, m_w, x, t, rng):
    """Fields from q at the grid x by t, without the part that Z can't see: w = m_w + L_B⁻ᵀ ε, then u_x W u_tᵀ."""
    w = m_w[:, None] + solve_triangular(
        L_B.T, rng.standard_normal((len(m_w), DRAWS)), lower=False
    )
    L = factors(settings, Z)
    u_x, u_t = (
        features(settings, Z, L, x, np.full(len(x), SPAN[0]))[0],
        features(settings, Z, L, np.zeros(len(t)), t)[1],
    )
    return np.einsum(
        "xa,abd,tb->dxt",
        u_x,
        w.reshape(len(Z[0]), len(Z[1]), DRAWS),
        u_t,
        optimize=True,
    )


def spread(values):
    return dict(
        mean=float(np.mean(values)),
        sd=float(np.std(values)),
        low=float(np.quantile(values, 0.025)),
        high=float(np.quantile(values, 0.975)),
    )


def answers(fields, summer, x, t, days, usual_at):
    """How much slower the glacier was in 2018 and 2019 than before 2016, and when and how far the summer of 2021 came."""
    out = dict(slow=[], peak=[], years=[])
    during = lambda a, b: (t >= a) & (t < b)
    for i in range(0, len(x), 4):
        before, after = (
            fields[:, i, during(2014, 2016)].mean(1),
            fields[:, i, during(2018, 2020)].mean(1),
        )
        rise = summer[:, i].max(1) - fields[:, i, during(2021.1, 2021.35)].min(1)
        out["slow"].append(
            dict(
                x=float(x[i]),
                usual=float(usual_at[i]),
                change=spread(100 * ((100 + after) / (100 + before) - 1)),
            )
        )
        out["peak"].append(
            dict(
                x=float(x[i]),
                day=spread((days[summer[:, i].argmax(1)] - 2021) * YEAR),
                rise=spread(rise),
            )
        )
    for year in range(2014, 2025):
        out["years"].append(
            dict(
                year=year,
                at_0=spread(fields[:, 0, during(year, year + 1)].mean(1)),
                at_20=spread(fields[:, 20, during(year, year + 1)].mean(1)),
            )
        )
    return out


if __name__ == "__main__":
    data, usual = load()
    settings, Z = saved_settings(), grid(*FINAL)
    L_B, m_w, bound = solve(summarise(settings, Z, data))
    x, t = np.arange(0, 48.5, 1.0), np.arange(SPAN[0], SPAN[1], 5 / YEAR)
    mean, var = zip(
        *(predict(settings, Z, L_B, m_w, np.full(len(t), at), t) for at in x),
        strict=True,
    )
    days = np.arange(2021 + 120 / YEAR, 2021 + 330 / YEAR, 0.5 / YEAR)
    fields, summer = (
        drawn(settings, Z, L_B, m_w, x, when, np.random.default_rng(CONFIG["seed"]))
        for when in (t, days)
    )
    # places run from the far end to the front
    said = dict(
        M=len(m_w),
        bound=float(bound),
        every=FINAL,
        **answers(fields, summer, x, t, days, usual[::-1][::2]),
    )
    np.savez_compressed(
        HERE / "fits/map.npz",
        x=x,
        t=t,
        mean=np.array(mean, "f4"),
        sd=np.sqrt(np.array(var)).astype("f4"),
        weights=m_w,
    )
    (HERE / "fits/map.json").write_text(json.dumps(said, indent=1))
    print(json.dumps(said))
