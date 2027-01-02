"""31.3: light and heavy carbon in the same box, and what made the methane."""

import jax
import jax.numpy as jnp
import numpy as np
from geobench.tutorials.settings import read_settings

from planet import TAU, TG, draws, march, record, save, span


CONFIG = read_settings(__file__)
KINDS = ("microbes", "fossil", "fire")
A, B = CONFIG["years"]
YEARS = np.arange(A, B + 1)
SCALE = CONFIG["scale"]


def rates(y, control):
    """All methane B and its heavy part H = B (1 + δ)   [Tg]: the drain is a little
    slower for the heavy one."""
    come, marks, tau, prefers = control
    mass, heavy = y
    gain = come.sum(), (come * (1 + marks / 1000)).sum()
    return gain[0] - mass / tau, gain[1] - heavy / tau * (1 - prefers / 1000)


def run(start, come, marks, tau, prefers):
    """Yearly means of the level   [ppb] and of δ   [permil]. `come` is (year, kind)."""
    count = len(come)
    same = lambda v: jnp.broadcast_to(v, (count, *jnp.shape(v)))
    begin = TG * start[0], TG * start[0] * (1 + start[1] / 1000)
    mass, heavy = march(rates, begin, (come, same(marks), same(tau), same(prefers)))[0]
    return mass / TG, 1000 * (heavy / mass - 1)


def unmix(seen, fire, marks, tau, prefers):
    """Microbes and fossil gas of each year from the level and its carbon."""
    level, carbon = seen
    count = len(level)
    rule = CONFIG["error"]
    fine = jnp.isfinite(carbon)
    carbon = jnp.where(fine, carbon, 0.0)
    begin = carbon[0]

    def misfit(x):
        two = x[2:].reshape(count, 2) * SCALE
        come = jnp.concatenate([two, fire[:, None]], 1)
        ppb, delta = run((level[0] + x[0], begin + x[1]), come, marks, tau, prefers)
        return jnp.concatenate(
            [
                (ppb - level) / rule["level"],
                jnp.where(fine, delta - carbon, 0.0) / rule["carbon"],
                (jnp.diff(two, axis=0) / CONFIG["wander"]).ravel(),
                x[1:2] / CONFIG["first"][0],
            ]
        )

    x = jnp.concatenate(
        [jnp.zeros(2), jnp.tile(jnp.array(CONFIG["guess"]) / SCALE, count)]
    )
    for _ in range(CONFIG["rounds"]):  # nearly linear: the third step is tiny
        slope = jax.jacfwd(misfit)(x)
        precision = slope.T @ slope
        x = x - jnp.linalg.solve(precision, slope.T @ misfit(x))
    cov = jnp.linalg.inv(precision)[2:, 2:] * SCALE**2
    return (
        x[2:].reshape(count, 2) * SCALE,
        cov,
        run(
            (level[0] + x[0], begin + x[1]),
            jnp.concatenate([x[2:].reshape(count, 2) * SCALE, fire[:, None]], 1),
            marks,
            tau,
            prefers,
        )
        + (level[0] + x[0], begin + x[1]),  # the air on the first of January
    )


def settings(rng, moved=KINDS + ("drain", "lifetime")):
    """One guess at everything that we only know roughly. What isn't `moved` stays."""
    push = lambda name, pair: pair[0] + pair[1] * rng.normal() * (name in moved)
    marks = jnp.array([push(k, CONFIG["signatures"][k]) for k in KINDS])
    tau = push("lifetime", (TAU, CONFIG["lifetime_error"]))
    return marks, tau, push("drain", CONFIG["drain"])


def guesses(rng, fires, count, moved=KINDS + ("drain", "lifetime", "fires")):
    """Many guesses, a row each: the fires, the marks, the lifetime and the drain."""
    rows = [settings(rng, moved) for _ in range(count)]
    size = CONFIG["fire_error"] * ("fires" in moved) * rng.normal(size=(count, 1))
    return jnp.asarray(fires * np.exp(size)), *map(jnp.stack, zip(*rows, strict=True))


def unsure(seen, fires, solve, rng, count, each):
    """Draws of the two taps with every doubt: (draw, year, kind)."""
    mean, cov, _ = solve(seen, *guesses(rng, fires, count))
    root = np.linalg.cholesky(np.asarray(cov))
    noise = rng.normal(size=(count, each, root.shape[-1]))
    some = np.asarray(mean).reshape(count, 1, -1) + noise @ root.transpose(0, 2, 1)
    return some.reshape(-1, len(YEARS), 2)


def means(two):
    """Over the early and the late years: (draw, kind) each."""
    inside = lambda k: (CONFIG[k][0] <= YEARS) & (CONFIG[k][1] >= YEARS)
    return [two[:, inside(k)].mean(1) for k in ("early", "late")]


def history(table, solve):
    """The two taps of each year, with every doubt, and what each doubt alone costs."""
    rng = np.random.default_rng(CONFIG["seed"])
    part = table.loc[A:B]
    carbon = ((part.d13c_n + part.d13c_s) / 2).values
    seen = jnp.asarray(part.ch4.values), jnp.asarray(carbon)
    fires = part.fires.ffill().values + CONFIG["biofuel"]  # the last year isn't out
    best, cov, fit = jax.tree.map(
        lambda v: v[0], solve(seen, *guesses(rng, fires, 1, ()))
    )
    some, doubts = unsure(seen, fires, solve, rng, CONFIG["tries"], 1), {}
    for name in (*KINDS, "drain", "lifetime", "fires"):
        one = np.asarray(solve(seen, *guesses(rng, fires, CONFIG["tries"], (name,)))[0])
        early, late = means(one)
        doubts[name] = dict(level=early[:, 1].std(), change=(late - early)[:, 1].std())
    noise = draws(best.ravel(), cov, CONFIG["draws"], CONFIG["seed"]).reshape(
        -1, len(YEARS), 2
    )
    early, late = means(noise)
    doubts["air"] = dict(level=early[:, 1].std(), change=(late - early)[:, 1].std())
    early, late = means(some)
    change = late - early
    return dict(
        years=YEARS,
        level=seen[0],
        carbon=carbon,
        fit=dict(level=fit[0], carbon=fit[1]),
        start=[float(v) for v in fit[2:]],
        fires=fires,
        best=np.asarray(best).T,
        range=[span(some[..., k]) for k in (0, 1)],
        early=[span(early[:, k]) for k in (0, 1)],
        late=[span(late[:, k]) for k in (0, 1)],
        change=[span(change[:, k]) for k in (0, 1)],
        microbes_share=span(change[:, 0] / change.sum(1)),
        fossil_rose=float((change[:, 1] > 0).mean()),
        doubts=doubts,
    )


def shortcut(table):
    """The balance of a settled box, used on each year as if the air had settled."""
    part = table.loc[A:B]
    carbon = ((part.d13c_n + part.d13c_s) / 2).values
    marks = {k: v[0] for k, v in CONFIG["signatures"].items()}
    fires = part.fires.ffill().values + CONFIG["biofuel"]
    growth = np.gradient(part.ch4.values)
    come = TG * (growth + part.ch4.values / TAU)
    mean = carbon - CONFIG["drain"][0]
    rest = come * mean - fires * marks["fire"]
    two = come - fires
    fossil = (rest - two * marks["microbes"]) / (marks["fossil"] - marks["microbes"])
    return dict(fossil=fossil, microbes=two - fossil, mean=mean)


def wait():
    """More gas from microbes from one day on: how long the level and δ take."""
    rule = CONFIG["step"]
    marks = jnp.array([CONFIG["signatures"][k][0] for k in KINDS])
    prefers = CONFIG["drain"][0]
    come = np.array(rule["taps"])
    level = come.sum() * TAU / TG
    heavy = (come * (1 + np.asarray(marks) / 1000)).sum() / come.sum()
    rest = 1000 * (heavy / (1 - prefers / 1000) - 1)
    out = dict(years=np.arange(rule["years"]) + 0.5, rest=[level, rest])
    for k, name in enumerate(("microbes", "fossil")):
        more = come + np.eye(3)[k] * rule["more"]
        ppb, delta = run(
            (level, rest), jnp.tile(more, (rule["years"], 1)), marks, TAU, prefers
        )
        new = more.sum() * TAU / TG
        end = 1000 * (
            (more * (1 + np.asarray(marks) / 1000)).sum()
            / more.sum()
            / (1 - prefers / 1000)
            - 1
        )
        half = lambda v, goal: float(
            np.interp(
                0.5, (np.asarray(v) - goal[0]) / (goal[1] - goal[0]), out["years"]
            )
        )
        out[name] = dict(
            level=ppb,
            carbon=delta,
            ends=[new, end],
            half=[half(ppb, (level, new)), half(delta, (rest, end))],
        )
    return out


def stay(found):
    """The level and its carbon if the taps had stayed from one year on."""
    rule = CONFIG["stay"]
    marks = jnp.array([CONFIG["signatures"][k][0] for k in KINDS])
    come = np.c_[found["best"].T, found["fires"]]
    from_ = rule["after"] < YEARS
    come[from_] = come[(rule["after"] - rule["mean"] < YEARS) & ~from_].mean(0)
    begin = tuple(found["start"])
    was = np.c_[found["best"].T, found["fires"]]
    args = marks, TAU, CONFIG["drain"][0]
    a, b = (run(begin, jnp.asarray(v), *args) for v in (was, come))
    return dict(went=[a[0], a[1]], stayed=[b[0], b[1]])


def worlds(found, solve):
    """Worlds that we made: does the range hold the truth?"""
    rule = CONFIG["worlds"]
    rng = np.random.default_rng(rule["seed"])
    held = []
    for _ in range(rule["count"]):
        steps = CONFIG["wander"] * rng.normal(size=(len(YEARS), 2))
        steps[0] = 0
        truth = np.array(rule["taps"]) + np.cumsum(steps, 0)
        burnt, *mine = (v[0] for v in guesses(rng, found["fires"], 1))
        come = jnp.concatenate([jnp.asarray(truth), burnt[:, None]], 1)
        begin = (float(found["level"][0]), float(found["carbon"][0]))
        ppb, delta = run(begin, come, *mine)
        seen = (
            ppb + CONFIG["error"]["level"] * rng.normal(size=len(YEARS)),
            jnp.where(  # with the gaps of the real record
                np.isfinite(found["carbon"]),
                delta + CONFIG["error"]["carbon"] * rng.normal(size=len(YEARS)),
                np.nan,
            ),
        )
        some = unsure(seen, found["fires"], solve, rng, rule["tries"], rule["each"])
        real = [v[0] for v in means(truth[None])]
        mine_ = means(some)
        for name, a, b in (
            ("level", mine_[0][:, 1], real[0][1]),
            ("change", (mine_[1] - mine_[0])[:, 1], (real[1] - real[0])[1]),
        ):
            low, high = np.quantile(a, [0.05, 0.95])
            held.append((name, low <= b <= high, a.mean() - b))
    return {
        k: dict(
            held=float(np.mean([h for n, h, _ in held if n == k])),
            off=float(np.sqrt(np.mean([o**2 for n, _, o in held if n == k]))),
        )
        for k in ("level", "change")
    } | dict(count=rule["count"])


if __name__ == "__main__":
    table = record()
    solve = jax.jit(jax.vmap(unmix, (None, 0, 0, 0, 0)))
    found = history(table, solve)
    found["shortcut"] = shortcut(table)
    found["wait"] = wait()
    found["stay"] = stay(found)
    found["worlds"] = worlds(found, solve)
    found["signatures"] = {k: v[0] for k, v in CONFIG["signatures"].items()}
    found["drain"] = CONFIG["drain"][0]
    found["inventory"] = dict(
        fossil=table.edgar_fossil.loc[A : B - 1].values,
        microbes=(table.edgar_livestock + table.edgar_rice + table.edgar_waste)
        .loc[A : B - 1]
        .values,
    )
    save("isotopes", found)
    say = lambda d: {
        k: np.round(np.asarray(v, float), 2).tolist() for k, v in d.items()
    }
    for k in ("early", "late", "change"):
        print(k, [say(v) for v in found[k]])
    print(say(found["microbes_share"]), found["fossil_rose"])
    print({k: say(v) for k, v in found["doubts"].items()})
    print(
        np.round(found["best"], 0),
        np.round(found["fit"]["carbon"] - found["carbon"], 3),
    )
    print(np.round(found["shortcut"]["fossil"], 0))
    print(
        {
            k: (found["wait"][k]["half"], found["wait"][k]["ends"])
            for k in ("microbes", "fossil")
        },
        found["wait"]["rest"],
        found["worlds"],
    )
    print(
        [np.round(v[1][-5:], 3) for v in found["stay"].values()],
        np.round(found["wait"]["microbes"]["carbon"][::6], 2),
    )
