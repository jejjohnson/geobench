"""Tutorial 16.2: how the quakes after a large one get fewer, four kernels scored on hidden months, a kernel without a formula, and the weeks that each one expects. Writes `fits/kernels.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from quakes import (
    DAYS,
    ENDS,
    HERE,
    KERNELS,
    SEEN,
    START,
    best,
    expected_until,
    log_likelihood,
    make,
    quakes,
    rate_at,
)
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MODELS = ("constant", "exponential", "two", "power")


def after_a_shock(times, start, end):
    """The quakes a day after a large one, in bins that get longer, and two curves for them: A e^(−t/w) + b, and K / (c + t)^p."""
    start, end = (
        (pd.Timestamp(when) - START).total_seconds() / 86400 for when in (start, end)
    )
    first = times[times >= start][0]
    since, whole = times[(times > first) & (times < end)] - first, end - first
    least, many = CONFIG["bins"]
    edges = np.append(0, least * 10 ** (np.arange(0, 20) / many))
    edges = np.append(edges[edges < whole], whole)
    curves = dict(
        exponential=(
            lambda t, p: p[0] * jnp.exp(-t / p[1]) + p[2],
            lambda p: p[0] * p[1] * -jnp.expm1(-whole / p[1]) + p[2] * whole,
        ),
        omori=(
            lambda t, p: p[0] / (p[1] + t) ** p[2],
            lambda p: (
                p[0] * ((p[1] + whole) ** (1 - p[2]) - p[1] ** (1 - p[2])) / (1 - p[2])
            ),
        ),
    )
    out = dict(
        quakes=len(since), days=whole, edges=edges, counts=np.histogram(since, edges)[0]
    )
    for name, (rate, total) in curves.items():

        @jax.jit
        @jax.value_and_grad
        def loss(q, rate=rate, total=total):
            p = jnp.exp(q)
            return total(p) - jnp.log(rate(since, p)).sum()

        # the exponent 1 itself divides by zero, so the search starts a little above
        start_at = np.log(np.array(CONFIG["start"][name]) * (1 + 1e-3))
        found = minimize(
            lambda q, loss=loss: [np.asarray(v) for v in loss(q)], start_at, jac=True
        )
        out[name] = dict(numbers=np.exp(found.x), score=-found.fun)
    return jax.tree.map(lambda v: v.tolist() if isinstance(v, np.ndarray) else v, out)


def free_kernel(times, end):
    """A kernel that is flat on each piece, by the EM algorithm: guess the parents, count the children in each piece, and again."""
    times = times[times < end]
    edges = np.append(0, np.geomspace(CONFIG["first"] / 86400, end, CONFIG["pieces"]))
    wide = np.diff(edges)
    later, sooner = np.nonzero(times[:, None] > times[None])
    piece = np.searchsorted(edges, times[later] - times[sooner], side="right") - 1
    piece = np.minimum(piece, len(wide) - 1)
    # how much of each piece the record has seen, over all the quakes
    seen = (np.clip((end - times)[:, None] - edges[:-1], 0, wide) / wide).sum(0)
    extra = CONFIG["weight"]
    base, children = len(times) / end / 2, np.full(len(wide), 0.5 / len(wide))
    for _ in range(CONFIG["rounds"]):
        each = (children / wide)[piece]
        rate = base + np.bincount(later, each, len(times))
        came = np.bincount(piece, each / rate[later], len(wide))
        base = (base / rate).sum() / end
        children = (came + extra) / (seen + extra * len(wide))
    return dict(base=base, edges=edges, children=children, came=came)


def score_free(kernel, times):
    """The log-likelihood of the hidden days under the free kernel."""
    edges, share = kernel["edges"], np.append(0, np.cumsum(kernel["children"]))
    hidden = times[times >= SEEN]
    lam = []
    for t in hidden:
        gap = t - times[times < t]
        piece = np.searchsorted(edges, gap, side="right") - 1
        inside = piece < len(kernel["children"])
        lam.append(
            kernel["base"] + (kernel["children"] / np.diff(edges))[piece[inside]].sum()
        )
    until = [
        np.interp(end - times[times < end], edges, share).sum() for end in (SEEN, DAYS)
    ]
    return np.log(lam).sum() - kernel["base"] * (DAYS - SEEN) - (until[1] - until[0])


def growing(name, p, times):
    """The log-likelihood of the hidden days so far, at each midnight."""
    days = np.arange(SEEN, DAYS + 1)
    logs = np.log(np.asarray(rate_at(name, p, times, times)))
    clock = np.asarray(expected_until(name, p, days, times))
    hidden = times >= SEEN
    so_far = np.array([logs[hidden & (times < day)].sum() for day in days])
    return so_far - (clock - clock[0])


def crps(made, truth):
    """How far a set of made counts is from the count that came: E|X − y| − E|X − X′| / 2."""
    x = np.sort(made)
    n = len(x)
    return (
        np.abs(x - truth).mean() - ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / n**2
    )


def forecasts(name, p, times, rng):
    """At each hidden midnight: how many quakes come in the next days, from many made continuations."""
    copies, longest = CONFIG["copies"], max(CONFIG["ahead"])
    starts = np.arange(SEEN, DAYS - longest + 1)
    out = {}
    counts = {ahead: [] for ahead in CONFIG["ahead"]}
    for start in starts:
        copy, time = make(
            name, p, start, start + longest, copies, rng, times[times < start]
        )
        for ahead in counts:
            counts[ahead].append(
                np.bincount(copy[time < start + ahead], minlength=copies)
            )
    for ahead, made in counts.items():
        made = np.array(made)
        came = np.array([((times >= s) & (times < s + ahead)).sum() for s in starts])
        middle, low, high = np.quantile(made, ENDS, axis=1)
        out[ahead] = dict(
            came=came.tolist(),
            middle=middle.tolist(),
            low=low.tolist(),
            high=high.tolist(),
            mean=made.mean(1).tolist(),
            inside=float(((came >= low) & (came <= high)).mean()),
            above=float((came > high).mean()),
            # by what factor the middle is off in a typical week, with one more on both sides because of the zeros
            factor=float(np.exp(np.abs(np.log((middle + 1) / (came + 1))).mean())),
            error=float(np.mean([crps(m, c) for m, c in zip(made, came, strict=True)])),
        )
    return out


if __name__ == "__main__":
    rng, times = np.random.default_rng(CONFIG["seed"]), quakes()
    hidden = int((times >= SEEN).sum())
    models = {}
    for name in MODELS:
        p, whole = best(name, times, SEEN), best(name, times, DAYS)
        law = KERNELS[name]
        models[name] = dict(
            seen=p.tolist(),
            whole=whole.tolist(),
            score=float(log_likelihood(name, jnp.asarray(p), times, SEEN, DAYS)),
            whole_score=float(
                log_likelihood(name, jnp.asarray(whole), times, 0.0, DAYS)
            ),
            growing=growing(name, jnp.asarray(p), times).tolist(),
        )
        if law is not None:
            until = law.before(np.array(CONFIG["spans"]), whole[2:], np)
            models[name]["children_until"] = (whole[1] * until).tolist()
        if name != "two":
            models[name]["next"] = forecasts(name, p, times, rng)
        print(
            name,
            {k: v for k, v in models[name].items() if k not in ("growing", "next")},
        )
        for ahead, f in models[name].get("next", {}).items():
            print(
                "  ", ahead, {k: f[k] for k in ("inside", "above", "factor", "error")}
            )
    free = {
        word: free_kernel(times, end) for word, end in (("seen", SEEN), ("whole", DAYS))
    }
    base = models["constant"]["score"]
    for m in models.values():
        m["gain"] = (m["score"] - base) / hidden
    gain = float((score_free(free["seen"], times) - base) / hidden)
    out = dict(
        quakes=len(times),
        hidden=hidden,
        shocks={name: after_a_shock(times, *ends) for name, *ends in CONFIG["shocks"]},
        models=models,
        free=dict(
            gain=gain,
            **{
                k: {q: np.asarray(v).tolist() for q, v in f.items()}
                for k, f in free.items()
            },
        ),
    )
    (HERE / "fits/kernels.json").write_text(json.dumps(out, indent=1))
    print({k: round(m["gain"], 3) for k, m in models.items()}, "free", round(gain, 3))
    print("free kernel", free["whole"]["base"], free["whole"]["children"].sum())
    for name, s in out["shocks"].items():
        print(name, s["quakes"], s["counts"], s["exponential"], s["omori"])
