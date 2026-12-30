"""Networks that read the quakes so far, against a power law, on Central Italy and on made catalogues of growing length. Writes `fits/history.json`.

pixi run dvc repro reports/xev-central-italy-history/dvc.yaml:fit_history
"""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from quakes import (
    CONFIG as QUAKES,
    DAYS,
    SEEN,
    best,
    log_likelihood,
    quakes,
    table_of_quakes,
)
from readers import CONFIG as READERS, KINDS, Power, log_prob, made, rate_at, trained

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
FITS = Path(__file__).parent / "fits"
MADE = READERS["made"]


def italy():
    """The quakes of the first year: days, and magnitudes above the smallest one."""
    times = quakes()  # without the second copies
    size = table_of_quakes().query("mw >= @QUAKES['magnitude']").set_index("day").mw
    return jnp.asarray(times), jnp.asarray(size.loc[times] - QUAKES["magnitude"])


def catalogue(end, seed):
    rng = np.random.default_rng([CONFIG["seed"], seed])
    return tuple(jnp.asarray(v) for v in made(rng, MADE, end))


def truth():
    """The power law that makes the made catalogues."""
    q = [np.log(MADE[k]) for k in ("base", "n", "c", "theta")] + [MADE["slope"]]
    return eqx.tree_at(lambda p: p.q, Power(None, True), jnp.array(q))


def over_constant(told, times):
    """A log-probability of the hidden quakes, for each of them, less that of the rate of the seen days."""
    seen, hidden = int((times < SEEN).sum()), int((times >= SEEN).sum())
    flat = hidden * np.log(seen / SEEN) - seen / SEEN * (DAYS - SEEN)
    return (float(told) - flat) / hidden


def after(reader):
    """The rate after a single quake of each magnitude that ends some quiet days."""
    quiet = CONFIG["quiet"]
    since = quiet + jnp.logspace(*CONFIG["since"])
    sizes = [m - QUAKES["magnitude"] for m in CONFIG["magnitudes"]]
    one = jnp.array([quiet])
    return [rate_at(reader, since, one, jnp.array([m])).tolist() for m in sizes]


def on_italy(reader):
    """What a reader says about the hidden quakes, its rate on some days, and how much its likelihood moves when the integral gets more nodes."""
    times, sizes = italy()
    whole = log_prob(reader, times, sizes, DAYS)
    fine = log_prob(reader, times, sizes, DAYS, CONFIG["fine_nodes"])
    told = whole - log_prob(reader, times, sizes, SEEN)
    when = jnp.arange(*CONFIG["days"])
    return dict(
        gain=over_constant(told, times),
        nodes=float(fine - whole) / len(times),
        days=np.asarray(rate_at(reader, when, times, sizes)).tolist(),
    )


def lost(reader):
    """How much worse than the truth a reader does on a made catalogue it hasn't seen, a quake."""
    times, sizes = catalogue(CONFIG["test_days"], 0)
    ends = [log_prob(r, times, sizes, CONFIG["test_days"]) for r in (truth(), reader)]
    return float(ends[0] - ends[1]) / len(times)


def one(kind, marked, seed, days, stop):
    """A reader fitted to the seen quakes of Italy (`days` is None), to a made catalogue, or to nothing (0 days)."""
    reader = KINDS[kind](jax.random.key(seed), marked)
    updates = CONFIG["updates"]
    if days is None:
        return on_italy(trained(reader, *italy(), SEEN, updates, stop))
    times, sizes = catalogue(days, 1)
    if days:
        # a network is stopped early here too, by the last days of the catalogue
        stop = None if kind == "power" else CONFIG["share"] * days
        reader = trained(reader, times, sizes, float(days), updates, stop)
    out = dict(quakes=len(times), lost=lost(reader), after=after(reader))
    out |= on_italy(reader)
    if kind == "net" and days == max(CONFIG["made_days"]):
        more = CONFIG["more"]
        taught = trained(reader, *italy(), SEEN, more["updates"], rate=more["rate"])
        out["more"] = on_italy(taught)["gain"]
    return out


if __name__ == "__main__":
    seeds, stop = range(CONFIG["seeds"]), CONFIG["stop"]
    groups = {
        "power": [("power", False, 0, None, None)],
        "power_marks": [("power", True, 0, None, None)],
        "net": [("net", False, k, None, None) for k in seeds],
        "net_marks": [("net", True, k, None, None) for k in seeds],
        "net_marks_stopped": [("net", True, k, None, stop) for k in seeds],
        "both": [("both", True, k, None, None) for k in seeds],
        "both_stopped": [("both", True, k, None, stop) for k in seeds],
    }
    tried = dict(net=CONFIG["made_seeds"], power=1, both=CONFIG["made_seeds"])
    learned = [
        (kind, True, k, days, None)
        for days in reversed(CONFIG["made_days"])
        for kind, many in tried.items()
        for k in range(many)
    ]
    unread = [t for t in learned if t[3] == max(CONFIG["made_days"])]
    unread = [(kind, True, k, 0, None) for kind, _, k, *_ in unread if kind != "both"]
    tasks = [*learned, *unread, *(task for group in groups.values() for task in group)]
    found = dict(zip(tasks, run_jobs(one, tasks, cores=CONFIG["cores"]), strict=True))

    times, sizes = (np.asarray(v) for v in italy())
    plain = best("power", times, SEEN)
    before = float(log_likelihood("power", plain, times, SEEN, DAYS))
    test, test_sizes = catalogue(CONFIG["test_days"], 0)
    each = float(log_prob(truth(), test, test_sizes, CONFIG["test_days"])) / len(test)
    level = np.log(len(test) / CONFIG["test_days"]) - 1
    gains = {k: [found[t]["gain"] for t in group] for k, group in groups.items()}
    keep = ("quakes", "lost", "gain", "nodes", "more")
    curve = [
        dict(kind=t[0], seed=t[2], days=t[3])
        | {k: found[t][k] for k in keep if k in found[t]}
        for t in learned
    ]
    unscored = [
        dict(kind=t[0], seed=t[2]) | {k: found[t][k] for k in ("gain", "lost")}
        for t in unread
    ]
    nodes = max(abs(one["nodes"]) for one in found.values())
    print(gains, *unscored, nodes, *curve, sep="\n")
    middle = sorted(seeds, key=lambda k: gains["net_marks"][k])[len(seeds) // 2]
    first = {d: found["net", True, 0, d, None] for d in CONFIG["made_days"]}
    drawn = {
        "power": found[groups["power_marks"][0]],
        "net": found[groups["net_marks"][middle]],
        "taught": first[max(CONFIG["made_days"])],
    }
    inside = (times >= CONFIG["days"][0]) & (times < CONFIG["days"][1])
    FITS.mkdir(exist_ok=True)
    (FITS / "history.json").write_text(
        json.dumps(
            dict(
                seen=int((times < SEEN).sum()),
                hidden=int((times >= SEEN).sum()),
                gains=gains,
                before=over_constant(before, times),
                unread=unscored,
                made=dict(quakes=len(test), constant=each - level),
                nodes={str(t): one["nodes"] for t, one in found.items()},
                curve=curve,
                after={str(v["quakes"]): v["after"] for v in first.values()}
                | dict(truth=after(truth())),
                days={k: v["days"] for k, v in drawn.items()},
                quakes=[times[inside].tolist(), sizes[inside].tolist()],
            )
        )
    )
