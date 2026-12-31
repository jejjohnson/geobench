"""Tutorial 22.6: what the fields of `fit_field.py` forecast for the days to come, against a running mean by hand. Writes `fits/field.json` and `fits/field.npz`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:score_field
"""

import json

import jax.numpy as jnp
import numpy as np
from by_day import CONFIG as SHARED, HERE, Gain
from fit_field import CONFIG as FIT, start
from scipy import stats

from geobench.tutorials.figures import rounded
from geobench.tutorials.graphs import distances
from geobench.tutorials.kernels import rbf
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def by_hand(days, base, span, km, few, lead):
    """The rate, times what came over what was expected near by and lately   [box day]: the log of it."""
    where = np.stack([days.east, days.north], 1)
    near = rbf(where, where, km)
    keep = np.exp(-1 / span)
    came, expected = near @ days.counts, near @ np.exp(base)
    top = low = np.zeros(len(near))
    out = np.zeros(base.shape)
    for t in range(base.shape[1] - lead):
        top, low = keep * top + came[:, t], keep * low + expected[:, t]
        out[:, t + lead] = np.log((top + few) / (low + few))
    return base + out


def alike(days, log_rate, lag):
    """What two boxes share, `lag` days apart: the mean product of came minus expected, over the product of what was expected."""
    hidden = ~days.known
    rate = np.exp(log_rate[:, hidden])
    left = days.counts[:, hidden] - rate
    where = np.stack([days.east, days.north], 1)
    away = distances(where, where)
    end = rate.shape[1] - lag
    top, low = left[:, :end] @ left[:, lag:].T, rate[:, :end] @ rate[:, lag:].T
    return [float(top[k].sum() / low[k].sum()) for a, b in CONFIG["far"] for k in [(away > a) & (away <= b)]]


def ranges(days, field, q, states, covariances, base, rng):
    """Each hidden day's fires in the whole country, one day ahead: the 5 %, 50 % and 95 % points, and the same if the field were known to be zero."""
    phi, keep = (np.asarray(v) for v in field.build(q))
    *_, own, level = (float(v) if np.ndim(v) == 0 else v for v in field.split(q))
    ends, many = [SHARED["quantiles"][0], 0.5, SHARED["quantiles"][1]], CONFIG["draws"]
    out, plain = [], []
    for t in np.flatnonzero(~days.known):
        P = keep[:, None] * covariances[t - 1] * keep + np.diag(1 - keep**2)
        z = keep * states[t - 1] + rng.standard_normal((many, len(keep))) @ np.linalg.cholesky(P).T
        rate = np.exp(base[:, t] + level + z @ phi.T)
        out.append(np.quantile(rng.poisson(rate * rng.gamma(own, 1 / own, rate.shape)).sum(1), ends))
        plain.append(np.quantile(rng.poisson(np.exp(base[:, t]).sum(), many), ends))
    return np.array(out), np.array(plain)


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    numbers = json.loads((HERE / "fits/field_numbers.json").read_text())
    days, base, _ = start(["days"])
    gain, hidden = Gain(days), ~days.known
    plain = gain(base)
    ahead, sums, kept = {}, {("none", 0): plain}, {}
    for name, its in numbers.items():
        field = start(FIT["sets"][name])[2]
        q = field.joined(its)
        _, states, covariances = field.filter(q, jnp.asarray(days.counts), jnp.asarray(base))
        for lead in CONFIG["leads"]:
            mean, spread = field.ahead(q, states, covariances, jnp.asarray(base), lead)
            full = np.concatenate([base[:, :lead], np.asarray(mean + spread / 2)], 1)
            ahead[name, lead] = full
            sums[name, lead] = gain(full)
        kept[name] = field, q, np.asarray(states), np.asarray(covariances)
    main = CONFIG["main"]
    field, q, states, covariances = kept[main]

    # the rival by hand: its three numbers are chosen on the known years, one day ahead
    known = Gain(days)
    y = days.counts[:, days.known]
    grid = {}
    for span in CONFIG["hand"]["days"]:
        for km in CONFIG["hand"]["km"]:
            for few in CONFIG["hand"]["fires"]:
                lr = by_hand(days, base, span, km, few, 1)[:, days.known]
                grid[span, km, few] = float((y * lr - np.exp(lr)).sum())
    hand = max(grid, key=grid.get)
    print("by hand", hand)
    for lead in CONFIG["leads"]:
        ahead["hand", lead] = by_hand(days, base, *hand, lead)
        sums["hand", lead] = gain(ahead["hand", lead])
    scores = {f"{a} {b}": gain.said(v) for (a, b), v in sums.items()}
    more = {f"{a} {b}": gain.said(v - plain) for (a, b), v in sums.items() if a != "none"}
    against = {f"{lead}": gain.said(sums[main, lead] - sums["hand", lead]) for lead in CONFIG["leads"]}
    for k, v in (scores | {f"field over hand {k}": v for k, v in against.items()}).items():
        print(k, {a: rounded(b, 4) for a, b in v.items()})

    count = days.counts[:, hidden].sum(0)
    wide, thin = ranges(days, field, q, states, covariances, base, rng)
    inside = {k: float(((v[:, 0] <= count) & (count <= v[:, 2])).mean()) for k, v in dict(field=wide, none=thin).items()}
    ends = stats.poisson.ppf(np.array(SHARED["quantiles"])[:, None], np.exp(ahead["hand", 1][:, hidden]).sum(0))
    inside["hand"] = float(((ends[0] <= count) & (count <= ends[1])).mean())
    print("inside", inside)
    right = base + np.log(count.sum() / np.exp(base[:, hidden]).sum())  # told the sum of the hidden years
    left = {k: {lag: alike(days, v, lag) for lag in CONFIG["lags"]} for k, v in dict(none=base, level=right, field=ahead[main, 1]).items()}
    print(left)

    # the parts, as they were known on each day
    phi, _ = (np.asarray(v) for v in field.build(q))
    n = len(field.spots)
    parts = np.stack([phi[:, i * n : (i + 1) * n] @ states[:, i * n : (i + 1) * n].T for i in range(len(field.parts))])
    weight = np.exp(base) / np.exp(base).sum(0)
    # the slowest part over the year, and how much of its variance the spots keep
    slow, month = (parts[-1] * weight).sum(0) + numbers[main]["level"], days.dates.month.to_numpy()
    seasons = {k: float(np.exp(slow[hidden & np.isin(month, v)].mean())) for k, v in CONFIG["seasons"].items()}
    lowest = int(np.argmin(np.where(hidden, slow, np.inf)))
    keeps = np.exp(numbers[main]["level"] + 0.5 * (phi**2).sum(1))
    # twice the memory with the same step from day to day: how much worse is the evidence?
    other = dict(numbers[main], size=[*numbers[main]["size"][:-1], numbers[main]["size"][-1] * 2**0.5], days=[*numbers[main]["days"][:-1], numbers[main]["days"][-1] * 2])
    twice = field.filter(field.joined(other), jnp.asarray(days.counts[:, days.known]), jnp.asarray(base[:, days.known]), False)[0]
    slower = dict(size=other["size"][-1], days=other["days"][-1], evidence=float(twice.sum()) - numbers[main]["evidence"])
    print(seasons, str(days.dates[lowest].date()), np.exp(slow[lowest]), keeps.mean(), keeps.min(), slower)
    shown = [days.dates.get_loc(d) for d in CONFIG["shown"]]
    year = days.dates.year.to_numpy()
    out = dict(
        boxes=len(base),
        days=len(days.dates),
        spots=n,
        states=phi.shape[1],
        numbers=numbers,
        hand=list(hand),
        scores=scores,
        more=more,
        against=against,
        inside=inside,
        left=left,
        far=CONFIG["far"],
        slow=dict(seasons=seasons, lowest=[str(days.dates[lowest].date()), float(np.exp(slow[lowest]))], twice=slower),
        keeps=[float(keeps.mean()), float(keeps.min())],
        series=dict(
            came=count.astype(int).tolist(),
            none=rounded(np.exp(base[:, hidden]).sum(0), 1),
            field=rounded(np.exp(ahead[main, 1][:, hidden]).sum(0), 1),
            range=rounded(wide[:, [0, 2]].T, 0),
            parts={k: rounded((parts[i] * weight).sum(0)[hidden], 3) for i, k in enumerate(field.parts)},
        ),
        years={int(v): dict(came=int(days.counts[:, year == v].sum()), none=float(np.exp(base[:, year == v]).sum()), field=float(np.exp(ahead[main, 1][:, year == v]).sum())) for v in np.unique(year)},
        shown={d: dict(came=int(days.counts[:, t].sum()), none=float(np.exp(base[:, t]).sum()), field=float(np.exp(ahead[main, 1][:, t]).sum())) for d, t in zip(CONFIG["shown"], shown, strict=True)},
    )
    print(out["years"], out["shown"])
    (HERE / "fits/field.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/field.npz", none=np.float32(base[:, shown]), ahead=np.float32(ahead[main, 1][:, shown]), parts=np.float32(parts[:, :, shown]), known=np.float32(parts[:, :, np.array(shown) - 1]))
