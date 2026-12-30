"""Tutorial 11.2: one box of heat, driven by the measured forcing, moves the location. What Zaragoza, the globe and both say about the delay, what follows for three futures, every cell of Iberia, and made-up records with a known delay. Writes `fits/energy_balance.json` and `fits/energy_balance.npz`."""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from box import CONFIG as BOX, DELAYS, driven, forcing, globe, globe_says, responses, shapes, to_come
from laws import three
from maps import YEARS
from node import SPAN
from pyrox_xtreme.primitives import gev_return_level
from rivals import CONFIG as RIVALS, MAXIMA, line, record, still
from scipy.stats import genextreme
from weigh import HERE, _foreseen, _weigh, later, posterior

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jax.random.key(CONFIG["seed"])
T100 = float(CONFIG["period"])
FUTURES = tuple(BOX["futures"])
NOW = int(YEARS[-1] - SPAN[0])
EVEN = np.full(len(DELAYS), 1 / len(DELAYS))


def shares(which, weights=None):
    """How likely each delay is, from draws of its number."""
    p = np.bincount(which, weights, minlength=len(DELAYS))
    return p / p.sum()


def of_delay(p):
    """Median and range of a delay from the shares of the grid, years. The first and the last delay are the ends of the prior."""
    middle = np.cumsum(p) - 0.5 * p
    at = np.interp([0.5, 0.05, 0.95], middle, np.log(DELAYS))
    return np.exp(at).tolist()


AHEAD = dict(years=YEARS, splits=CONFIG["splits"], ahead=CONFIG["next"])


def one_place(y, force, first, belief):
    """The record of one cell with each belief about the delay, and the two laws without physics."""
    out, many = {}, 2 ** CONFIG["log_curves"]
    futures = {k: shapes(force[k], first)[0] for k in FUTURES}
    rise = shapes(force["stays"], first)[1]
    for name, p in dict(even=EVEN, globe=belief).items():
        curves, warm, which = driven(KEY, many, futures["stays"], p)
        warm, which = np.asarray(warm), np.asarray(which)
        said = posterior(KEY, y, curves)
        n, a = which[said.curve], warm[said.curve]
        up = np.asarray(gev_return_level(T100, 0.0, said.scale, said.shape))
        level = np.asarray(curves[said.curve])[:, 0] - a * futures["stays"][n, 0]
        ahead = {}
        for k, shape in futures.items():
            where = level[:, None] + a[:, None] * shape[n]
            ahead[k] = dict(
                location=np.round(three(where), 3).tolist(),
                level=np.round(three(where + up[:, None]), 3).tolist(),
                # what is still to come after the last year of the record
                more=three(where[:, -1] - where[:, NOW]),
            )
        out[name] = dict(
            evidence=said.evidence,
            worth=said.worth,
            belief=shares(n).tolist(),
            delay=of_delay(shares(n)),
            warming=three(a),
            per_watt=three(a / rise[n]),
            scale=three(said.scale),
            shape=three(said.shape),
            futures=ahead,
            later=later(KEY, y, curves, **AHEAD),
        )
    for name, make in dict(line=line, still=still).items():
        curves = make(KEY, many // 4)
        said = posterior(KEY, y, curves)
        where = np.asarray(curves[said.curve])
        out[name] = dict(
            evidence=said.evidence,
            worth=said.worth,
            location=np.round(three(where), 3).tolist(),
            later=later(KEY, y, curves, **AHEAD),
        )
    # one delay at a time: the level and the warming that go with it
    out["each"] = []
    for i, d in enumerate(CONFIG["dial"]):
        k = int(abs(DELAYS - d).argmin())
        alone = np.eye(len(DELAYS))[k]
        curves, warm, _ = driven(
            jax.random.fold_in(KEY, i), many // 4, futures["stays"], alone
        )
        said = posterior(KEY, y, curves)
        a = np.asarray(warm)[said.curve]
        level = np.asarray(curves[said.curve])[:, 0] - a * futures["stays"][k, 0]
        out["each"].append(
            dict(
                delay=float(DELAYS[k]),
                evidence=said.evidence,
                level=float(np.median(level)),
                warming=float(np.median(a)),
                more={
                    q: three(a * (v[k, -1] - v[k, NOW])) for q, v in futures.items()
                },
                shape={q: np.round(v[k], 4).tolist() for q, v in futures.items()},
            )
        )
    return out


@partial(jax.jit, static_argnames="many")
def everywhere(tops, curves, seen, many):
    """Evidence, worth, the log-score of each year and the curves, for each cell."""

    def one(y):
        said, s, xi, evidence, worth = _weigh(KEY, y, seen, curves, many)
        where = curves[said].astype(float)
        return evidence, worth, _foreseen(y, where, s, xi), said

    return jax.lax.map(one, tops)


def every_place(tops, shape, belief):
    asked, out = CONFIG["map"], {}
    size = {k: 2**v for k, v in asked["log_curves"].items()}
    box, warm, _ = driven(KEY, size["box"], shape, belief)
    pools = dict(
        box=box, line=line(KEY, size["line"]), still=still(KEY, size["still"])
    )
    tops = jnp.asarray(tops)
    for name, curves in pools.items():
        curves = curves[:, : len(YEARS)]
        evidence, worth, _, said = everywhere(
            tops, curves, jnp.ones(len(YEARS), bool), asked["draws"]
        )
        out[name], out[name + "_worth"] = np.asarray(evidence), np.asarray(worth)
        if name == "box":
            out["warming"] = np.quantile(
                np.asarray(warm)[np.asarray(said)], (0.5, 0.05, 0.95), axis=1
            ).T
        split = CONFIG["splits"][-1]
        scores = everywhere(tops, curves, jnp.asarray(split >= YEARS), asked["draws"])[2]
        out[name + "_later"] = np.asarray(scores)[:, split < YEARS].sum(1)
        print(name, np.median(out[name]), out[name + "_later"].mean(), worth.min(), flush=True)
    return out


def made(force, first):
    """Records with a known delay: how wide the range of the delay is, and whether it holds the truth."""
    asked, out = CONFIG["made"], []
    rng = np.random.default_rng(CONFIG["seed"])
    m, s, xi = asked["law"]
    for years in asked["lengths"]:
        r = longer(force, first, years)
        for delay in asked["delays"]:
            k = int(abs(DELAYS - delay).argmin())
            where = m + asked["rise"] * r[k]
            a, b, c = jax.random.split(jax.random.fold_in(KEY, years), 3)
            many = 2 ** asked["log_curves"]
            which = jax.random.randint(a, (many,), 0, len(DELAYS))
            level = m + RIVALS["reach"] * jax.random.normal(b, (many, 1))
            warm = asked["rise"] * jax.random.normal(c, (many, 1))
            pool = (level + warm * jnp.asarray(r)[which]).astype(jnp.float32)
            y = genextreme.rvs(
                -xi, loc=where, scale=s, size=(asked["records"], years), random_state=rng
            )
            said = everywhere(
                jnp.asarray(y), pool, jnp.ones(years, bool), asked["draws"]
            )
            found = np.array(
                [of_delay(shares(np.asarray(which)[v])) for v in np.asarray(said[3])]
            )
            row = dict(
                years=years,
                delay=float(DELAYS[k]),
                holds=float(((found[:, 1] <= DELAYS[k]) & (DELAYS[k] <= found[:, 2])).mean()),
                low=float(np.median(found[:, 1])),
                middle=float(np.median(found[:, 0])),
                high=float(np.median(found[:, 2])),
                worth=float(np.quantile(np.asarray(said[1]), 0.05)),
            )
            out.append(row)
            print({k: round(v, 2) for k, v in row.items()}, flush=True)
    return out


def longer(force, first, years):
    """`shapes` for a record that ends in the same year and began earlier, scaled by the rise since 1950."""
    r = np.asarray(responses(jnp.asarray(force), jnp.asarray(DELAYS)))
    last = YEARS[-1] - first + 1
    r = r[:, last - years : last]
    rise = r[:, -1] - r[:, -len(YEARS)]
    return (r - r.mean(1, keepdims=True)) / rise[:, None]


if __name__ == "__main__":
    table = forcing()
    first = int(table.index[0])
    force = {k: to_come(table, k) for k in FUTURES}
    belief, gain = globe_says(force["stays"][: YEARS[-1] - first + 1], first)
    y = record(CONFIG["place"])
    out = dict(
        years=[int(YEARS[0]), int(YEARS[-1]), int(SPAN[-1])],
        maxima=y.tolist(),
        first=first,
        forcing={k: np.round(v, 3).tolist() for k, v in force.items()},
        quiet=np.round((table.total - table.volcanic + table.volcanic.mean()).to_numpy(), 3).tolist(),
        globe=dict(
            first=int(globe().index[0]),
            seen=np.round(globe().to_numpy(), 3).tolist(),
            belief=belief.tolist(),
            delay=of_delay(belief),
            gain=np.round(gain, 4).tolist(),
        ),
        delays=DELAYS.tolist(),
    )
    print("globe", np.round(out["globe"]["delay"], 1), [(round(DELAYS[i], 1), gain[i].round(2)) for i in range(0, 81, 20)])
    out["place"] = one_place(y, force, first, belief)
    for k in ("even", "globe"):
        v = out["place"][k]
        print(k, {q: np.round(v[q], 2).tolist() for q in ("evidence", "worth", "delay", "warming", "per_watt", "scale", "shape")}, v["later"])
        print({f: (w["location"][-1], np.round(w["level"][-1], 1).tolist(), np.round(w["more"], 2).tolist()) for f, w in v["futures"].items()})
    print({k: (out["place"][k]["evidence"], out["place"][k]["later"], out["place"][k]["location"][NOW]) for k in ("line", "still")})
    print([(round(e["delay"], 1), round(e["evidence"], 2), round(e["warming"], 2)) for e in out["place"]["each"]])
    out["made"] = made(force["stays"], first)
    shape = shapes(force["stays"], first)[0]
    cells = every_place(np.load(MAXIMA)["maxima"].T.astype(float), shape, belief)
    lead = cells["box"] - cells["line"]
    lead_later = cells["box_later"] - cells["line_later"]
    out["cells"] = dict(
        wins=float((lead > 0).mean()),
        lead=np.quantile(lead, [0.5, 0.05, 0.95]).tolist(),
        wins_later=float((lead_later > 0).mean()),
        lead_later=np.quantile(lead_later, [0.5, 0.05, 0.95]).tolist(),
        moves=float(((cells["box"] - cells["still"]) > 0).mean()),
        warming=np.median(cells["warming"][:, 0]).item(),
        rises=float((cells["warming"][:, 1] > 0).mean()),
    )
    print(out["cells"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/energy_balance.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/energy_balance.npz", **{k: v.astype("f4") for k, v in cells.items()})
