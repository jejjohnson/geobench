"""Tutorial 27.2: does the next leak know how long ago the last one was? Weibull pauses at
each machine, and what is left of them for a satellite."""

import jax
import numpy as np
from numpyro.distributions import Weibull
from plumax.population import conditional_occurrence_probability, conditional_wait_time
from pyrox_xtreme.point_processes.operators import RenewalProcess
from scipy.optimize import minimize_scalar
from scipy.special import gamma
from scipy.stats import chi2
from site_record import TAILS, by_machine, load, quiet, save

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
AGES = np.array(CONFIG["ages"])


def pauses(leaks, every, minutes):
    """The pauses between the leaks of one machine in hours, counting only the time in
    which no leak of `every` machine is on, if each ended with a leak, and when it began."""
    clock = np.r_[0, np.cumsum(quiet(every, minutes))] / 60
    begin = leaks[:, 1] + 1
    length = clock[np.r_[leaks[1:, 0] + 1, minutes]] - clock[begin]
    return (
        np.maximum(length, CONFIG["least"]),
        np.r_[np.ones(len(leaks) - 1, bool), False],
        begin,
    )


def log_chance(shape, scale, pause, ended):
    """The log of the Weibull density of a pause that ended, or of the chance that it gets
    so long."""
    a = pause / scale
    return ended * (np.log(shape / scale) + (shape - 1) * np.log(a)) - a**shape


def fitted(pause, ended, memory=True):
    """The best shape and scale. Without memory the shape is one."""
    scale = lambda c: (
        ((pause**c).sum() / ended.sum()) ** (1 / c)
    )  # the best one for a shape
    if not memory:
        return 1.0, scale(1.0)
    cost = lambda c: -log_chance(c, scale(c), pause, ended).sum()
    shape = minimize_scalar(cost, bounds=CONFIG["shapes"], method="bounded").x
    return shape, scale(shape)


def life_table(pause, ended):
    """The chance per hour that the next leak begins, by the time since the last one."""
    out = []
    for low, high in zip(AGES[:-1], AGES[1:], strict=True):
        hours = np.clip(pause - low, 0, high - low).sum()
        k = (ended & (pause >= low) & (pause < high)).sum()
        ends = [
            chi2.ppf(TAILS[0], 2 * k) / 2 if k else 0.0,
            chi2.ppf(TAILS[1], 2 * k + 2) / 2,
        ]
        out.append(
            dict(
                low=low,
                high=high,
                leaks=k,
                hours=hours,
                rate=k / hours,
                ends=np.array(ends) / hours,
            )
        )
    return out


def one(pause, ended, begin, minutes, rng):
    """The fit of one machine, its range, and its gain on hidden parts of the record."""
    shape, scale = fitted(pause, ended)
    shapes = []
    for _ in range(CONFIG["draws"]):
        i = rng.integers(len(pause), size=len(pause))
        if ended[i].sum() >= CONFIG["fewest"]:
            shapes.append(fitted(pause[i], ended[i])[0])
    part = begin * CONFIG["blocks"] // minutes
    gain = 0.0
    for k in np.unique(part):
        here = part == k
        for memory, sign in ((True, 1), (False, -1)):
            p = fitted(pause[~here], ended[~here], memory)
            gain += sign * log_chance(*p, pause[here], ended[here]).sum()
    return dict(
        pauses=ended.sum(),
        shape=shape,
        scale=scale,
        ends=np.quantile(shapes, TAILS),
        mean=pause.sum() / ended.sum(),
        gain=gain,
    )


def machines(rng):
    site = load()
    minutes, out, kept = len(site["on"]), {}, {}
    for name, join in (("counted", False), ("joined", True)):
        rows = []
        every = by_machine(site, join)
        for k, leaks in enumerate(every):
            p = pauses(leaks, every, minutes)
            kept[name, k] = p
            rows.append(dict(name=str(site["sources"][k]), **one(*p, minutes, rng)))
        out[name] = rows
    tank = len(site["sources"]) - 1
    pause, ended, _ = kept["joined", tank]
    shape, scale, mean = (out["joined"][tank][k] for k in ("shape", "scale", "mean"))
    age = np.geomspace(AGES[1] / 2, AGES[-1], CONFIG["points"])
    # plumax's answers for the time after one leak at time 0, in hours
    site_law = RenewalProcess(Weibull(scale, shape), 1e6)
    past = (np.zeros(1), np.ones(1, bool))
    return dict(
        out,
        tank=dict(
            name=str(site["sources"][tank]),
            table=life_table(pause, ended),
            age=age,
            hazard=shape / scale * (age / scale) ** (shape - 1),
            flat=1 / mean,
            quiet=[
                dict(
                    hours=q,
                    wait=float(conditional_wait_time(site_law, *past, q)),
                    shift=float(
                        conditional_occurrence_probability(
                            site_law, *past, q, CONFIG["shift"]
                        )
                    ),
                )
                for q in CONFIG["quiet"]
            ],
            flat_shift=1 - np.exp(-CONFIG["shift"] / mean),
        ),
    )


def what_looks_see(rng):
    """Made sites with three kinds of memory and the same share of the time on: how alike
    are two looks, and how many pairs of looks does it take to tell them apart?"""
    c = CONFIG["looks"]
    on, share = {}, {}
    for shape in c["shapes"]:
        n = c["cycles"]
        quiet = c["pause"] / gamma(1 + 1 / shape) * rng.weibull(shape, n)
        edges = np.cumsum(np.c_[quiet, rng.exponential(c["spell"], n)].ravel())
        clock = np.arange(0, edges[-1], c["step"])
        on[shape] = np.searchsorted(edges, clock) % 2 == 1
        share[shape] = on[shape].mean()
    rows = []
    for gap in c["gaps"]:
        d = round(gap / c["step"])
        table = {}
        for shape, s in on.items():
            a, b = s[:-d], s[d:]
            table[shape] = np.array(
                [[(~a & ~b).mean(), (~a & b).mean()], [(a & ~b).mean(), (a & b).mean()]]
            )
        plain = table[1.0]
        bits = {k: (t * np.log(t / plain)).sum() for k, t in table.items()}
        rows.append(
            dict(
                gap=gap,
                again={k: t[1, 1] / t[1].sum() for k, t in table.items()},
                pairs={
                    k: np.log(c["sure"]) / b if b > 0 else None
                    for k, b in bits.items()
                    if k != 1.0
                },
            )
        )
    return dict(share=share, rows=rows)


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    save("memory", dict(site=machines(rng), looks=what_looks_see(rng)))
