"""The numbers of the page on sums, products and amplitudes."""

import json

import numpy as np
from combine import BUOY, CENTRE, HERE, MODELS, YEAR, cruises, daily, season, weather
from scipy.optimize import minimize

from geobench.tutorials.kernels import GaussianProcess
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


TOLD, LEADS, EVERY = (
    CONFIG["told"],
    CONFIG["leads"],
    CONFIG["every"],
)  # days of weather that a forecast sees, days that it looks ahead, days between two forecasts
BUOY_SPLIT = CONFIG["buoy_split"]


def nats(error, spread):
    return float(
        np.mean(-0.5 * (error / spread) ** 2 - np.log(spread) - 0.5 * np.log(2 * np.pi))
    )


def settings(name, x, y):
    """The settings with the largest evidence, rounded to two digits so that the page can print them."""
    k, start = MODELS[name]
    middle = np.log([*start, 0.5])
    loss = lambda t: (
        -GaussianProcess(
            lambda a, b: k(a, b, *np.exp(t[:-1])), x, y, np.exp(t[-1])
        ).evidence
    )
    found = min(
        (
            minimize(
                loss,
                middle + d,
                method="L-BFGS-B",
                bounds=[(m - 2.3, m + 2.3) for m in middle],
            )
            for d in (0, 0.4, -0.4)
        ),
        key=lambda r: r.fun,
    )
    return [float(f"{v:.2g}") for v in np.exp(found.x)]


def compare():
    year, value, mine = cruises()
    x, y, late, later = (
        year[mine] - CENTRE,
        value[mine],
        year[~mine] - CENTRE,
        value[~mine],
    )
    cold = lambda t: ((12 * t) % 12 < 4) | ((12 * t) % 12 >= 11)  # December to April
    out = {}
    for name, (k, _) in MODELS.items():
        *q, noise = settings(name, x, y)
        fit = GaussianProcess(lambda a, b, k=k, q=q: k(a, b, *q), x, y, noise)
        guess, spread = fit(late)
        error = guess - later
        inside = abs(error) < 1.645 * spread
        out[name] = dict(
            settings=q,
            noise=noise,
            evidence=fit.evidence,
            left_out=rms(fit.left_out[0]),
            later=rms(error),
            nats=nats(error, spread),
            cover={
                p: float(inside[c].mean())
                for p, c in (("winter", cold(late)), ("rest", ~cold(late)))
            },
            spread={
                p: float(spread[c].mean())
                for p, c in (("winter", cold(late)), ("rest", ~cold(late)))
            },
            error={
                p: rms(error[c])
                for p, c in (("winter", cold(late)), ("rest", ~cold(late)))
            },
        )
    return dict(models=out, winter=int(cold(late).sum()), rest=int((~cold(late)).sum()))


def months():
    """The spread of all cruises around two waves a year, month by month."""
    from geobench.tutorials.kernels import yearly_waves

    year, value, _ = cruises()
    H = yearly_waves(year)
    rest = value - H @ np.linalg.lstsq(H, value, rcond=None)[0]
    month = (12 * year).astype(int) % 12
    return dict(
        spread=[float(rest[month == m].std()) for m in range(12)],
        count=[int((month == m).sum()) for m in range(12)],
        phase=(year % 1).round(4).tolist(),
        rest=rest.round(3).tolist(),
    )


def lead_times():
    """Forecasts of the buoy, 1 to 30 days ahead: from the season alone, from season plus weather, and "as today"."""
    day, value = daily()
    t = 1950 + (day + 0.5) / YEAR - CENTRE
    old = np.flatnonzero(t < BUOY_SPLIT - CENTRE)[::5]
    x, y = t[old], value[old]
    # the season has the settings of the ship's sum; the weather and the noise are the buoy's own, from the years before
    forget = BUOY["before_2012"]["days"]
    grid = [(w, n) for w in (0.8, 1.0, 1.2, 1.4) for n in (0.1, 0.2, 0.3)]
    ship = settings("sum", *(lambda a, b, m: (a[m] - CENTRE, b[m]))(*cruises()))
    base = lambda a, b: season(a, b, *ship[:2])
    size, noise = max(
        grid,
        key=lambda g: (
            GaussianProcess(
                lambda a, b: base(a, b) + weather(a, b, g[0], forget / YEAR), x, y, g[1]
            ).evidence
        ),
    )
    both = lambda a, b: base(a, b) + weather(a, b, size, forget / YEAR)
    level = y.mean()
    known = dict(zip(day.tolist(), value.tolist(), strict=True))
    first = int(np.ceil((BUOY_SPLIT - 1950) * YEAR)) + TOLD
    starts = [d for d in range(first, int(day[-1]) - LEADS, EVERY) if d in known]
    errors = {k: [[] for _ in range(LEADS)] for k in ("season", "both", "same")}
    shown = []
    for d in starts:
        recent = [q for q in range(d - TOLD + 1, d + 1) if q in known]
        X = np.r_[x, 1950 + (np.array(recent) + 0.5) / YEAR - CENTRE]
        Y = np.r_[y, [known[q] for q in recent]]
        ahead = 1950 + (np.arange(d + 1, d + LEADS + 1) + 0.5) / YEAR - CENTRE
        G = np.linalg.solve(both(X, X) + noise**2 * np.eye(len(X)), Y - level)
        parts = dict(
            season=level + base(ahead, X) @ G,
            both=level + both(ahead, X) @ G,
            same=np.full(LEADS, known[d]),
        )
        truth = np.array([known.get(q, np.nan) for q in range(d + 1, d + LEADS + 1)])
        for k, v in parts.items():
            for i, e in enumerate(v - truth):
                if np.isfinite(e):
                    errors[k][i].append(float(e))
        if (
            (d - first) % (3 * EVERY) == 0
            and np.isfinite(truth).all()
            and len(recent) == TOLD
        ):
            shown.append(
                dict(
                    day=int(d),
                    past=[round(known[q], 2) for q in recent],
                    truth=truth.round(2).tolist(),
                    season=parts["season"].round(2).tolist(),
                    both=parts["both"].round(2).tolist(),
                )
            )
    return dict(
        starts=len(starts),
        size=size,
        noise=noise,
        forget=forget,
        rmse={k: [rms(e) for e in v] for k, v in errors.items()},
        shown=shown,
    )


if __name__ == "__main__":
    said = dict(compare=compare(), months=months(), lead=lead_times())
    (HERE / "fits/combine.json").write_text(json.dumps(said, indent=1) + "\n")
    for k, v in said["compare"].pop("models").items():
        print(
            k,
            json.dumps(
                {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()}
            ),
        )
    print(
        said["compare"], np.round(said["months"]["spread"], 2), said["months"]["count"]
    )
    print(
        {k: v for k, v in said["lead"].items() if k not in ("rmse", "shown")},
        len(said["lead"]["shown"]),
    )
    for k, v in said["lead"]["rmse"].items():
        print(k, np.round(v, 2)[[0, 1, 2, 4, 6, 9, 13, 19, 29]])
