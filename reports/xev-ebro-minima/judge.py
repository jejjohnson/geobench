"""Which law of the river has a range that holds the truth? Short and long records are drawn from two laws that are known, and fitted with each of the three. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from minima import CONFIG as KEPT
from minima import ENDS, HERE, LAWS, NAMES, level, on_grid
from pyrox_xtreme.primitives import gev_log_prob
from scipy.stats import genextreme

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def asker(law):
    """A compiled function from the minima of one record to the median and the ends of the long level, m³/s."""
    name, back = ("log", np.exp) if law == "log" else ("river", lambda x: x)
    grid = on_grid(name, floor=law == "floored", many=CONFIG["cells"])
    cells = [grid.cells[k] for k in NAMES]
    levels = back(level(KEPT["period"], cells))
    order = np.argsort(levels)
    sorted_levels, start = jnp.asarray(levels[order]), jnp.asarray(grid.prior[order])
    unknowns = [jnp.asarray(c[order]) for c in cells]

    @jax.jit
    def ask(x):
        y = -jnp.log(x) if law == "log" else -x
        total = jax.lax.scan(
            lambda t, one: (t + gev_log_prob(one, *unknowns), None), start, y
        )[0]
        w = jax.nn.softmax(total)
        return jnp.interp(jnp.array(ENDS), jnp.cumsum(w) - 0.5 * w, sorted_levels)

    return ask


def truths():
    """Two laws like that of the river: one with a floor, and one for the logarithms. Each has the medians of its posterior."""
    laws = json.loads((HERE / "fits/fit.json").read_text())["river"]["spans"]["since"][
        "laws"
    ]
    out = {}
    for law, back in {"floored": lambda x: x, "log": np.exp}.items():
        place, width, shape = (p[0] for p in laws[law]["parameters"])
        out[law] = genextreme(-shape, place, width), back
    return out


def judged(answers, truth):
    """How the median and the range of many records compare with the truth."""
    middle, low, high = answers.T
    return dict(
        inside=float(((low <= truth) & (truth <= high)).mean()),
        negative=float((low < 0).mean()),
        off=float(np.median(middle) - truth),
        error=float(rms(middle - truth)),
        width=float(np.median(high - low)),
    )


if __name__ == "__main__":
    rng, asks, out = (
        np.random.default_rng(CONFIG["seed"]),
        {k: asker(k) for k in LAWS},
        {},
    )
    for name, (law, back) in truths().items():
        truth = float(back(-law.isf(1 / KEPT["period"])))
        out[name] = dict(truth=truth)
        for years in CONFIG["years"]:
            size = (CONFIG["records"], years)
            records = back(-law.rvs(size, random_state=rng))
            out[name][str(years)] = {
                k: judged(np.array([asks[k](jnp.asarray(x)) for x in records]), truth)
                for k in LAWS
            }
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
