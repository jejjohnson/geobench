"""The fits of tutorial 19.2 on the flights of 2019: a trend that isn't one, and the level of a flight.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:fit_season
"""

import json

import numpy as np
from fit_marks import alike_levels
from plumes import ENDS, HERE, flights_of
from scipy import optimize, stats

from geobench.kb.backends.numpy.costs import ordinary_least_squares
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIDE = stats.norm.ppf(ENDS[1])  # standard errors to an end of a range


def strips_of(logs, flight, strip):
    """For each strip: its flight, how many plumes, their mean, and the squares around it."""
    _, of = np.unique(strip, return_inverse=True)
    n = np.bincount(of)
    mean = np.bincount(of, logs) / n
    square = np.bincount(of, (logs - mean[of]) ** 2)
    its = np.zeros(len(n), int)
    its[of] = flight
    return its, n, mean, square, of


def strip_after_strip(read, mu, sd, tau, own):
    """The log-density of each strip's sizes, given the earlier strips of the same flight.

    A strip has a level of its own, `own` wide, on top of the flight's. The first result
    scores a strip as a whole, the second plume by plume from the earlier strips alone.
    """
    its, n, means, square, of = read
    out, early, now, k = np.zeros(len(n)), np.zeros(len(n), bool), -1, 0
    ahead = np.zeros(len(n))
    for i in range(len(n)):
        if its[i] != now:
            now, k, mean, var = its[i], 0, mu, tau**2
        own_mean = own**2 + sd**2 / n[i]
        out[i] = -0.5 * (
            n[i] * np.log(2 * np.pi)
            + 2 * (n[i] - 1) * np.log(sd)
            + square[i] / sd**2
            + np.log(n[i] * (own_mean + var))
            + (means[i] - mean) ** 2 / (own_mean + var)
        )
        wide = var + own**2 + sd**2
        ahead[i] = -0.5 * (
            n[i] * np.log(2 * np.pi * wide)
            + (square[i] + n[i] * (means[i] - mean) ** 2) / wide
        )
        early[i] = k < CONFIG["first_strips"]
        gain = var / (var + own_mean)
        mean, var, k = mean + gain * (means[i] - mean), var * (1 - gain), k + 1
    return out, ahead, early, of


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    plumes, _ = flights_of("2019")
    logs, flight = np.log(plumes.rate.to_numpy()), plumes.flight_id.to_numpy()
    strip = plumes.strip_id.to_numpy()
    days = (plumes.began - plumes.began.min()).dt.total_seconds().to_numpy() / 86400
    months = days / 30
    gao = (plumes.aircraft == "GAO").to_numpy(float)
    one = np.ones(len(logs))
    F = flight.max() + 1
    rows = [np.flatnonzero(flight == j) for j in range(F)]
    again = rng.integers(0, F, (CONFIG["redrawn"], F))
    out = dict(lines={})
    for name, X in (
        ("alone", np.c_[one, months]),
        ("aircraft", np.c_[one, months, gao]),
    ):
        beta = ordinary_least_squares(X, logs)
        out["lines"][name] = beta.tolist()
        miss = logs - X @ beta
        cover = miss.var(ddof=X.shape[1]) * np.linalg.inv(X.T @ X)
        # sums of each flight, so that a set of flights drawn again is a sum of these
        G = np.array([X[r].T @ X[r] for r in rows])
        g = np.array([X[r].T @ logs[r] for r in rows])
        with_flights = np.array(
            [np.linalg.solve(G[a].sum(0), g[a].sum(0))[1] for a in again]
        )
        out[name] = dict(
            change=float(np.exp(beta[1]) - 1),
            plumes=(
                np.exp(beta[1] + WIDE * np.sqrt(cover[1, 1]) * np.array([-1, 1])) - 1
            ).tolist(),
            flights=(np.exp(np.quantile(with_flights, ENDS)) - 1).tolist(),
        )
    # campaigns without a trend: how often do plumes that count one by one find one?
    m = CONFIG["made"]
    _, inside, between = alike_levels(logs, flight)
    X = np.c_[one, months]
    back = np.linalg.inv(X.T @ X)
    found = {}
    for name, tau in (("alike", between), ("independent", 0.0)):
        made = rng.normal(0, tau, (m["campaigns"], F))[:, flight]
        made += rng.normal(0, inside, made.shape)
        beta = made @ X @ back
        miss = made - beta @ X.T
        error = np.sqrt(miss.var(1, ddof=2) * back[1, 1])
        found[name] = float((np.abs(beta[:, 1]) > WIDE * error).mean())
    # and the next strip, from the strips before it. The settings come from one half of the
    # flights, and the score from the other half
    half = flight % 2
    scored, plain, first = (
        np.zeros(len(logs)),
        np.zeros(len(logs)),
        np.zeros(len(logs), bool),
    )
    alone = np.zeros(len(logs))
    settings = []
    for k in (0, 1):
        a, b = half != k, half == k
        read = strips_of(logs[a], flight[a], strip[a])

        def loss(q, read=read):
            return -strip_after_strip(read, q[0], *np.exp(q[1:]))[0].sum()

        q = optimize.minimize(loss, CONFIG["start"], method="Nelder-Mead").x
        settings.append([q[0], *np.exp(q[1:])])
        each, ahead, early, of = strip_after_strip(
            strips_of(logs[b], flight[b], strip[b]), q[0], *np.exp(q[1:])
        )
        count = np.bincount(of)
        scored[b], first[b] = (each / count)[of], early[of]
        alone[b] = (ahead / count)[of]
        plain[b] = stats.norm.logpdf(logs[b], logs[a].mean(), logs[a].std())
    n = np.bincount(flight, ~first)

    def gained(gain):
        by = np.bincount(flight, gain * ~first)
        drawn = by[again].sum(1) / n[again].sum(1)
        return dict(
            gain=float(gain[~first].mean()),
            range=np.quantile(drawn, ENDS).tolist(),
        )

    out |= dict(
        found=found,
        spread=[float(inside), float(between)],
        strips=dict(settings=settings, whole=gained(scored - plain))
        | gained(alone - plain),
        level=[float(logs[flight == j].mean()) for j in range(F)],
        when=[float(months[flight == j][0]) for j in range(F)],
        gao=[int(gao[flight == j][0]) for j in range(F)],
        plumes=np.bincount(flight).tolist(),
    )
    (HERE / "fits/season.json").write_text(json.dumps(out, default=float))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
