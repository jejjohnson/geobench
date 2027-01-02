"""31.4: more gas or less OH? The same record, told both ways, and what other gases add."""

import jax
import jax.numpy as jnp
import numpy as np
from geobench.tutorials.settings import read_settings

from planet import TAU, TG, draws, march, record, save, settle, span


CONFIG = read_settings(__file__)
ISOTOPES = read_settings(str(__file__).replace("stories", "isotopes"))
A, B = CONFIG["years"]
YEARS = np.arange(A, B + 1)
COUNT = len(YEARS)
MARKS = jnp.array([ISOTOPES["signatures"][k] for k in ("microbes", "fossil", "fire")])
LOST = CONFIG["methyl_chloroform"]
NAMED = 15  # the unknowns that aren't yearly


def rates(y, control):
    """Methane and its heavy part   [Tg], and methyl chloroform   [ppt]."""
    come, marks, tau, prefers, oh, fast, left = control
    mass, heavy, other = y
    share = CONFIG["oh_share"]
    speed = (share * oh + 1 - share) / tau
    gain = come.sum(), (come * (1 + marks / 1000)).sum()
    return (
        gain[0] - speed * mass,
        gain[1] - speed * heavy * (1 - prefers / 1000),
        left - (fast * oh + LOST["slow"]) * other,
    )


def world(x, story, seen, fires):
    """Everything that the unknowns say: each of them is 0 with an error of 1 before the
    data. `story` says how far the taps and the OH may move from one year to the next."""
    taps, drain = story
    knob = lambda pair, k: pair[0] + pair[1] * x[k]
    start = CONFIG["start"]
    marks = MARKS[:, 0] + MARKS[:, 1] * x[3:6]
    tau = TAU + ISOTOPES["lifetime_error"] * x[6]
    prefers = knob(ISOTOPES["drain"], 7)
    fast = LOST["fast"] * jnp.exp(LOST["fast_error"] * x[8])
    burnt = fires * jnp.exp(ISOTOPES["fire_error"] * x[9])
    when = jnp.asarray(YEARS - LOST["at"])
    left = LOST["left"][0] * jnp.exp(
        LOST["left"][1] * x[12] - when * knob(LOST["fading"], 13)
    )
    yearly = x[NAMED:].reshape(4, COUNT)
    walk = lambda v: jnp.cumsum(v.at[0].set(0.0))
    wobble = CONFIG["wobble"] * yearly[3]
    microbes = knob(start["microbes"], 10) + taps * walk(yearly[0]) + wobble
    fossil = knob(start["fossil"], 11) + taps * walk(yearly[1])
    oh = 1 + drain * walk(yearly[2])
    begin = TG * (seen["level"][0] + start["level"] * x[0])
    delta = seen["carbon"][0] + start["carbon"] * x[1]
    other = seen["first"] * (1 + start["other"] * x[2])
    come = jnp.stack([microbes, fossil, burnt], 1)
    same = lambda v: jnp.broadcast_to(v, (COUNT, *jnp.shape(v)))
    mass, heavy, left_over = march(
        rates,
        (begin, begin * (1 + delta / 1000), other),
        (
            come,
            same(marks),
            same(tau),
            same(prefers),
            oh,
            same(fast),
            left / LOST["gigagrams"],
        ),
    )[0]
    return dict(
        level=mass / TG,
        carbon=1000 * (heavy / mass - 1),
        other=left_over,
        tap=come.sum(1),
        microbes=microbes,
        fossil=fossil,
        oh=oh,
    )


def misfits(x, story, seen, fires, used):
    """In units of their error: the records in `used` (1 or 0), then the unknowns."""
    said = world(x, story, seen, fires)
    rule = CONFIG["error"]
    error = dict(
        level=rule["level"],
        carbon=rule["carbon"],
        other=jnp.hypot(rule["other"][0] * seen["other"], rule["other"][1]),
    )
    parts = []
    for k, name in enumerate(("level", "carbon", "other")):
        fine = jnp.isfinite(seen[name])
        gap = said[name] - jnp.where(fine, seen[name], said[name])
        parts.append(used[k] * gap / error[name])
    return jnp.concatenate([*parts, x])


def records(table):
    part = table.loc[A:B]
    return dict(
        level=jnp.asarray(part.ch4.values),
        carbon=jnp.asarray((part.d13c_n + part.d13c_s).values / 2),
        other=jnp.asarray(part.mcf.values),
        # the first of January lies between two yearly means, and this gas falls fast
        first=float(np.sqrt(table.mcf[A - 1] * table.mcf[A])),
    ), jnp.asarray(part.fires.ffill().values + ISOTOPES["biofuel"])


def tell(seen, fires):
    """Each story on each set of records: the best fit, its evidence and its draws."""

    @jax.jit
    def fit(story, used):
        best, cov, s = settle(
            lambda x: misfits(x, story, seen, fires, used),
            jnp.zeros(NAMED + 4 * COUNT),
        )
        r = misfits(best, story, seen, fires, used)
        return best, cov, -0.5 * (r @ r) - jnp.log(s).sum(), r[: 3 * COUNT] ** 2

    many = jax.jit(jax.vmap(world, (0, None, None, None)))
    a, b = (
        (k[0] <= YEARS) & (k[1] >= YEARS) for k in (CONFIG["early"], CONFIG["late"])
    )
    change = lambda v: np.asarray(v)[..., b].mean(-1) - np.asarray(v)[..., a].mean(-1)
    out = {}
    for data, used in CONFIG["records"].items():
        out[data] = {}
        for name, story in CONFIG["stories"].items():
            best, cov, score, missed = fit(jnp.array(story), jnp.array(used, float))
            said = world(best, story, seen, fires)
            some = many(
                jnp.asarray(draws(best, cov, CONFIG["draws"], CONFIG["seed"])),
                jnp.array(story),
                seen,
                fires,
            )
            moved = {k: change(some[k]) for k in ("tap", "microbes", "fossil")}
            moved["oh"] = 100 * change(some["oh"])
            out[data][name] = dict(
                score=float(score),
                missed=np.asarray(missed).reshape(3, -1).sum(1),
                fit={k: np.asarray(v) for k, v in said.items()},
                range={k: span(np.asarray(some[k])) for k in ("tap", "oh")},
                change={k: span(v) for k, v in moved.items()},
                tied=float(np.corrcoef(moved["tap"], moved["oh"])[0, 1])
                if story[0] and story[1]
                else None,
                cloud=np.c_[moved["oh"], moved["tap"]][: CONFIG["cloud"]],
            )
    return out


def simple(come, oh, marks, years, start):
    """The plain box, for the thought experiments."""
    same = lambda v: jnp.broadcast_to(v, (years, *jnp.shape(v)))
    begin = (start[0] * TG, start[0] * TG * (1 + start[1] / 1000), 1.0)
    prefers = ISOTOPES["drain"][0]
    mass, heavy, _ = march(
        rates,
        begin,
        (
            same(come),
            same(marks),
            same(TAU),
            same(prefers),
            same(oh),
            same(0.0),
            same(0.0),
        ),
    )[1]
    return np.append(start[0], mass / TG), np.append(
        start[1], 1000 * (heavy / mass - 1)
    )


def twins():
    """Two worlds: more gas by a few per cent, or a drain that is as much slower."""
    rule = CONFIG["twins"]
    marks = MARKS[:, 0]
    rest = rule["level"]
    come = rest * TG / TAU
    fire = rule["fire"]
    both = come - fire
    # the split that keeps the carbon at rest
    delta, prefers = rule["carbon"], ISOTOPES["drain"][0]
    mean = (1 + delta / 1000) * (1 - prefers / 1000) * come
    have = both * (1 + marks[0] / 1000) + fire * (1 + marks[2] / 1000)
    fossil = float((mean - have) / ((marks[1] - marks[0]) / 1000))
    tap = jnp.array([both - fossil, fossil, fire])
    years = rule["years"]
    more = rule["more"] * come
    # all of the drain slows, not only its OH
    less = 1 - (1 - 1 / (1 + rule["more"])) / CONFIG["oh_share"]
    cases = dict(
        both=(tap * (1 + rule["more"]), 1.0),
        oh=(tap, less),
        microbes=(tap + jnp.array([more, 0, 0]), 1.0),
        fossil=(tap + jnp.array([0, more, 0]), 1.0),
        fire=(tap + jnp.array([0, 0, more]), 1.0),
    )
    out = dict(years=np.arange(years + 1), more=more, tap=np.asarray(tap))
    for name, (v, oh) in cases.items():
        level, carbon = simple(v, oh, marks, years, (rest, delta))
        out[name] = dict(level=level, carbon=carbon)
    return out


def fading(table):
    """How well methyl chloroform can tell the OH of one year, as it runs out."""
    level = table.mcf.loc[CONFIG["clock_from"] : B]
    fast = LOST["fast"]
    doubt = LOST["left"][0] * LOST["left"][1] / LOST["gigagrams"] / level.values
    rule = CONFIG["error"]["other"]
    read = np.sqrt(2) * np.hypot(rule[0], rule[1] / level.values) / 2
    speed = -np.log(level.shift(-1) / level.shift(1)).values / 2
    return dict(
        years=level.index,
        level=level.values,
        speed=speed,
        doubt=100 * np.hypot(doubt, read) / fast,
        leftover=100 * doubt / fast,
    )


if __name__ == "__main__":
    table = record()
    seen, fires = records(table)
    found = dict(
        years=YEARS,
        seen={k: np.asarray(v) for k, v in seen.items()},
        twins=twins(),
        fading=fading(table),
        told=tell(seen, fires),
    )
    cams = table.oh_cams.loc[A:B]
    found["cams"] = (
        100 * (cams / cams.loc[CONFIG["cams"][0] : CONFIG["cams"][1]].mean() - 1).values
    )
    save("stories", found)
    t = found["twins"]
    print(
        {
            k: (
                np.round(t[k]["level"][[5, 20]] - t[k]["level"][0], 2),
                np.round(t[k]["carbon"][[5, 10, 20]] - t[k]["carbon"][0], 3),
            )
            for k in ("both", "oh", "microbes", "fossil", "fire")
        },
        t["tap"],
        np.abs(t["both"]["level"] - t["oh"]["level"]).max(),
    )
    say = lambda d: [round(float(d[k]), 1) for k in ("low", "mid", "high")]
    for data, stories in found["told"].items():
        for name, s in stories.items():
            print(
                data,
                name,
                round(s["score"], 1),
                np.round(s["missed"], 0),
                {k: say(v) for k, v in s["change"].items()},
                s["tied"],
            )
    f = found["fading"]
    print(f["years"][::4].values, f["doubt"][::4].round(1), f["leftover"][::4].round(1))
