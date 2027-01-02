"""31.2: a box for each hemisphere, the time to mix across the equator, and the OH on each side."""

import jax
import jax.numpy as jnp
import numpy as np
from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings

from planet import TAU, TG, draws, march, record, save, settle, span


CONFIG = read_settings(__file__)
HALF = TG / 2  # Tg of methane for one ppb in one hemisphere


def sides(both, ratio):
    """Two rates whose mean is `both`, the north `ratio` times the south."""
    south = 2 * both / (1 + ratio)
    return jnp.array([south * ratio, south])


def drains(both, share, ratio):
    """The drain of each half: only the OH, a `share` of it all, differs between them."""
    return sides(both * share, ratio) + both * (1 - share)


def rates(y, control):
    """Two boxes, north first: what comes in, what the drain takes, what crosses."""
    come, lost, mixing = control
    return come - lost * y - (y - y[::-1]) / mixing


def rate_matrix(mixing, tau):
    """The same with no tap, as a matrix."""
    return np.array(jax.jacfwd(lambda y: rates(y, (0.0, 1 / tau, mixing)))(jnp.ones(2)))


def clock(table):
    """The time to mix from sulphur hexafluoride, which has no drain."""
    rule = CONFIG["clock"]
    a, b = rule["years"]
    seen = jnp.asarray(table.loc[a:b, ["sf6_n", "sf6_s"]].values)
    count = len(seen)

    def parts(x):
        mixing, share = jnp.exp(x[0]), rule["north"][0] + rule["north"][1] * x[1]
        come = jnp.exp(x[4:])
        each = 2 * come[:, None] * jnp.array([share, 1 - share])
        return mixing, share, each

    def run(x):
        mixing, _, each = parts(x)
        zero = jnp.zeros((count, 2))
        return march(rates, x[2:4], (each, zero, jnp.full(count, mixing)))[0]

    def misfit(x):
        bend = jnp.diff(x[4:]) / rule["wander"]
        return jnp.concatenate(
            [((run(x) - seen) / rule["error"]).ravel(), x[1:2], bend]
        )

    guess = jnp.concatenate(
        [jnp.array([0.2, 0.0]), seen[0], jnp.full(count, jnp.log(0.25))]
    )
    best, cov, _ = settle(misfit, guess)
    some = draws(best, cov, CONFIG["draws"], CONFIG["seed"])
    gap = np.asarray(run(best))
    return dict(
        years=np.arange(a, b + 1),
        seen=np.asarray(seen).T,
        fit=gap.T,
        mixing=span(np.exp(some[:, 0])),
        known=span(  # if the share of the north were known
            np.exp(
                some[:, 0]
                - np.cov(some[:, 0], some[:, 1])[0, 1]
                / some[:, 1].var()
                * (some[:, 1] - some[:, 1].mean())
            )
        ),
        gap=float(np.mean(np.asarray(seen)[:, 0] - np.asarray(seen)[:, 1])),
    ), np.exp(some[:, 0])


def tuned(seen, error, mixing, ratio, tau, wander):
    """The taps of both halves, year by year, for one (mixing, ratio, lifetime)."""
    count = len(seen)
    lost = jnp.tile(drains(1 / tau, CONFIG["methane"]["oh_share"], ratio), (count, 1))
    mix = jnp.full(count, mixing)

    def misfit(x):
        come = x[2:].reshape(count, 2) * CONFIG["scale"]
        out = march(rates, x[:2] * 1000, (come / HALF, lost, mix))[0]
        bend = jnp.diff(come, axis=0) / wander
        return jnp.concatenate([((out - seen) / error).ravel(), bend.ravel()])

    guess = jnp.concatenate([seen[0] / 1000, jnp.tile(jnp.array([4.0, 1.5]), count)])
    # the boxes are linear in the taps, so one step from any guess is the answer
    slope = jax.jacfwd(misfit)(guess)
    precision = slope.T @ slope
    best = guess - jnp.linalg.solve(precision, slope.T @ misfit(guess))
    return best[2:].reshape(count, 2) * CONFIG["scale"], jnp.linalg.inv(precision)[
        2:, 2:
    ] * CONFIG["scale"] ** 2


def methane(table, mixings):
    """The taps of both halves, year by year, for a few ratios of the OH."""
    rule = CONFIG["methane"]
    a, b = rule["years"]
    seen = jnp.asarray(table.loc[a:b, ["ch4_n", "ch4_s"]].values)
    years = np.arange(a, b + 1)
    rng = np.random.default_rng(CONFIG["seed"])
    solve = jax.jit(tuned)
    middle = float(np.median(mixings))
    out = dict(years=years, seen=np.asarray(seen).T, cases={})
    spell = lambda v, k: v[:, (years >= k[0]) & (years <= k[1])].mean(1)
    for ratio in rule["ratios"]:
        best, _ = solve(seen, rule["error"], middle, ratio, TAU, rule["wander"])
        some = []
        for m in rng.choice(mixings, rule["tries"]):
            tau = rng.normal(TAU, CONFIG["lifetime_error"])
            mean, cov = solve(seen, rule["error"], m, ratio, tau, rule["wander"])
            some.append(draws(mean.ravel(), cov, 1, rng.integers(1 << 30)))
        some = np.concatenate(some).reshape(-1, len(years), 2)
        early, late = (spell(some, rule[k]) for k in ("early", "late"))
        out["cases"][str(ratio)] = dict(
            north=np.asarray(best[:, 0]),
            south=np.asarray(best[:, 1]),
            range=[span(some[..., k]) for k in (0, 1)],
            share=span((early[:, 0] + late[:, 0]) / (early.sum(1) + late.sum(1))),
            early=[span(early[:, k]) for k in (0, 1)],
            late=[span(late[:, k]) for k in (0, 1)],
            change=[span(late[:, k] - early[:, k]) for k in (0, 1)],
            difference=span(early[:, 0] - early[:, 1]),
        )
    return out


def parity(table, mixings):
    """How strong the OH is in the north over the south, from methyl chloroform: a grid
    over the ratio, and for each the best lifetime, leftover emissions and their fading."""
    rule = CONFIG["parity"]
    a, b = rule["years"]
    part = table.loc[a:b]
    seen = jnp.asarray(part[["mcf_n_old", "mcf_s_old"]].values)
    count = len(seen)
    grid = np.linspace(*rule["ratios"][:2], rule["ratios"][2])

    def run(x, ratio):
        tau, first, fade = jnp.exp(x[2]), jnp.exp(x[3]), jnp.exp(x[4])
        mixing = jnp.exp(x[5])
        when = jnp.arange(count)
        gone = first * jnp.exp(-when * fade)  # ppt a year, in the north only
        come = jnp.stack([gone, 0 * gone], 1)
        lost = jnp.tile(drains(1 / tau, rule["oh_share"], ratio), (count, 1))
        return march(rates, jnp.exp(x[:2]), (come, lost, jnp.full(count, mixing)))[0]

    spread = np.log(mixings).std()

    def misfit(x, ratio):
        out = run(x, ratio)
        # an error of both halves together says nothing of the gap between them, and x[6]
        # is an error of the gap that all years share: few stations stand for a half
        apart = jnp.log(out / seen)
        both, gap = apart.mean(1), apart[:, 0] - apart[:, 1] + rule["stations"] * x[6]
        prior = [
            (x[2] - jnp.log(rule["lifetime"][0])) / rule["lifetime"][1],
            (x[3] - jnp.log(rule["leftover"][0])) / rule["leftover"][1],
            (x[4] - jnp.log(rule["fading"][0])) / rule["fading"][1],
            (x[5] - np.log(np.median(mixings))) / spread,
            x[6],
        ]
        return jnp.concatenate(
            [both / rule["error"], gap / rule["between"], jnp.array(prior)]
        )

    guess = jnp.array(
        [
            *np.log(np.asarray(seen[0])),
            jnp.log(5.3),
            jnp.log(2.0),
            jnp.log(0.2),
            0.25,
            0.0,
        ]
    )

    def one(ratio):
        best, _, s = settle(lambda x: misfit(x, ratio), guess)
        r = misfit(best, ratio)
        return -0.5 * (r @ r) - jnp.log(s).sum(), best

    score, best = jax.lax.map(jax.jit(one), jnp.asarray(grid))
    chance = np.exp(score - score.max())
    chance /= chance.sum()
    low, mid, high = weighted_quantiles(grid, np.asarray(chance), [0.05, 0.5, 0.95])
    top = int(np.argmax(chance))
    model = np.asarray(run(best[top], grid[top]))
    strong = int(np.argmin(np.abs(grid - rule["models"])))
    other = np.asarray(run(best[strong], grid[strong]))
    gap = lambda v: 200 * (v[:, 0] - v[:, 1]) / v.sum(1)
    return dict(
        grid=grid,
        chance=chance,
        ratio=dict(mid=mid, low=low, high=high),
        years=np.arange(a, b + 1),
        seen=gap(np.asarray(seen)),
        fit=gap(model),
        models=gap(other),
        nats=float(score[top] - score[strong]),
        leftover=[float(np.exp(v[3])) for v in (best[top], best[strong])],
        lifetime=float(np.exp(best[top][2])),
        level=np.asarray(seen).T,
    )


def puff(mixing):
    """A puff that is let go in the north, and how the two boxes share it."""
    rule = CONFIG["puff"]
    w, v = np.linalg.eig(rate_matrix(mixing, TAU))
    years = np.linspace(0, rule["years"], rule["points"])
    start = np.linalg.solve(v, np.array([1.0, 0.0]))
    path = (v[None] * np.exp(years[:, None] * w)[:, None]) @ start
    return dict(years=years, north=path[:, 0], south=path[:, 1], times=np.sort(-1 / w))


if __name__ == "__main__":
    table = record()
    beat, mixings = clock(table)
    found = dict(
        tau=TAU,
        oh_share=CONFIG["methane"]["oh_share"],
        clock=beat,
        puff=puff(float(beat["mixing"]["mid"])),
    )
    found["methane"] = methane(table, mixings)
    found["parity"] = parity(table, mixings)
    save("two_boxes", found)
    say = lambda d: {
        k: np.round(np.asarray(v, float), 3).tolist() for k, v in d.items()
    }
    print("mixing", say(beat["mixing"]), say(beat["known"]), found["puff"]["times"])
    for r, c in found["methane"]["cases"].items():
        print(
            r,
            say(c["share"]),
            [say(v) for v in (*c["early"], *c["late"], *c["change"], c["difference"])],
        )
    p = found["parity"]
    print(
        say(p["ratio"]),
        p["nats"],
        p["leftover"],
        p["lifetime"],
        p["fit"].round(2),
        p["seen"].round(2),
        p["models"].round(2),
    )
