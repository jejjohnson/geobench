"""31.1: one number for the whole air, a tap and a drain."""

import jax.numpy as jnp
import numpy as np
from geobench.tutorials.settings import read_settings

from planet import HERE, TAU, TG, march, record, save, span


CONFIG = read_settings(__file__)
PLANET = read_settings(HERE / "planet.py")
ERROR = PLANET["lifetime"]["error"]
OLD, LAST = CONFIG["before"], CONFIG["last"]
RNG = np.random.default_rng(CONFIG["seed"])


def tap(level, tau, half=1):
    """What came in each year: the growth, and what the drain took   [Tg/yr]."""
    growth = (level.shift(-half) - level.shift(half)) / (2 * half)
    return TG * (growth + level / tau)


def taps(table):
    """The tap of each year, the means of a few spells, and the error of the lifetime."""
    level = table.ch4
    taus = RNG.normal(TAU, ERROR, CONFIG["draws"])
    recent = tap(level, TAU).loc[CONFIG["first"] : LAST - 1]
    spells = {}
    for name, (a, b) in CONFIG["spells"].items():
        each = np.array([tap(level, t).loc[a:b].mean() for t in taus])
        spells[name] = span(each)
    a, b = (CONFIG["spells"][k] for k in CONFIG["change"])
    change = [
        tap(level, t).loc[b[0] : b[1]].mean() - tap(level, t).loc[a[0] : a[1]].mean()
        for t in taus
    ]
    wide = tap(level, TAU, CONFIG["smooth"]).dropna()
    return dict(
        years=recent.index,
        tap=recent.values,
        drain=(TG * level / TAU).loc[recent.index].values,
        level=level.loc[recent.index].values,
        spells=spells,
        change=span(np.array(change)),
        long=dict(years=wide.index[::5], tap=wide.values[::5]),
    )


def follow(level, tap_, tau, count):
    """`count` years with a tap that stays as it is: each year's mean from the last."""
    kept, rest = np.exp(-1 / tau), tap_ * tau / TG
    return rest + (level - rest) * kept ** np.arange(1, count + 1)


def learn(x):
    """Draws of (memory, resting level, noise) of a box from a run of yearly levels: a
    regression of each year on the year before."""
    old, new = x[:-1], x[1:]
    a = np.c_[old - old.mean(), np.ones(len(old))]
    cov = np.linalg.inv(a.T @ a)
    best = cov @ a.T @ new
    rest = ((new - a @ best) ** 2).sum()
    n = CONFIG["draws"]
    noise = np.sqrt(rest / RNG.chisquare(len(old) - 2, n))
    c = best + noise[:, None] * RNG.multivariate_normal(np.zeros(2), cov, n)
    memory = c[:, 0]
    fine = (memory > 0) & (memory < 1)  # a box that forgets, and that can settle
    memory, noise = memory[fine], noise[fine]
    settled = (c[fine, 1] - memory * old.mean()) / (1 - memory)
    return memory, settled, noise, dict(memory=best[0], share=fine.mean())


def forecast(table):
    """Learn from the first years, and say the rest."""
    a, b = CONFIG["forecast"]["learn"]
    level = table.ch4
    x = level.loc[a:b].values
    years = np.arange(b + 1, LAST + 1)
    n = len(years)
    memory, settled, noise, best = learn(x)
    at = np.full(len(memory), x[-1])
    path = []
    for _ in years:
        at = settled + (at - settled) * memory + noise * RNG.normal(size=len(at))
        path.append(at)
    path = np.array(path).T
    mine = (
        TG * np.mean(x[1:] - np.exp(-1 / TAU) * x[:-1]) / (1 - np.exp(-1 / TAU)) / TAU
    )
    when = np.arange(a, b + 1)
    climb = np.polyfit(when, x, 1)[0]
    late = CONFIG["forecast"]["late"]
    slope = np.polyfit(when[-late:], x[-late:], 1)[0]
    says = dict(
        box=follow(x[-1], mine, TAU, n),
        line=x[-1] + climb * (years - b),
        late=x[-1] + slope * (years - b),
        same=np.full(n, x[-1]),
    )
    seen = level.loc[years].values
    rms = lambda v, k: float(np.sqrt(np.mean((v[k] - seen[k]) ** 2)))
    calm = years <= CONFIG["forecast"]["calm"]
    return dict(
        years=years,
        seen=seen,
        learned=dict(years=when, level=x),
        says=says,
        tap=mine,
        settles=mine * TAU / TG,
        range=span(path),
        lifetime=span(-1 / np.log(memory)),
        lifetime_best=-1 / np.log(best["memory"]),
        kept=best["share"],
        rest=span(settled),
        off={
            k: dict(calm=rms(v, calm), later=rms(v, ~calm), last=v[-1] - seen[-1])
            for k, v in says.items()
        },
    )


def backtest(table, years=CONFIG["backtest"]["ahead"]):
    """The same rivals from every starting year, a few years ahead."""
    rule = CONFIG["backtest"] | dict(ahead=years)
    level = table.ch4
    out = {k: [] for k in ("box", "rising", "line", "same")}
    starts = range(CONFIG["first"] + rule["window"] - 1, LAST + 1 - min(rule["ahead"]))
    kept = np.exp(-1 / TAU)
    for now in starts:
        x = level.loc[now - rule["window"] + 1 : now].values
        each = TG * (x[1:] - kept * x[:-1]) / (1 - kept) / TAU
        mine = each.mean()
        climb = np.polyfit(np.arange(len(each)), each, 1)
        slope = np.polyfit(np.arange(len(x)), x, 1)[0]
        ahead = np.arange(1, max(rule["ahead"]) + 1)
        seen = level.reindex(now + ahead).values
        out["box"].append(follow(x[-1], mine, TAU, len(ahead)) - seen)
        at, path = x[-1], []
        for more in np.polyval(climb, len(each) - 1 + ahead):
            at = follow(at, more, TAU, 1)[0]
            path.append(at)
        out["rising"].append(np.array(path) - seen)
        out["line"].append(x[-1] + slope * ahead - seen)
        out["same"].append(x[-1] - seen)
    miss = {k: np.array(v) for k, v in out.items()}
    return dict(
        starts=list(starts),
        ahead=rule["ahead"],
        miss={k: [v[:, h - 1] for h in rule["ahead"]] for k, v in miss.items()},
        rms={
            k: [np.sqrt(np.nanmean(v[:, h - 1] ** 2)) for h in rule["ahead"]]
            for k, v in miss.items()
        },
        count=[int(np.isfinite(miss["box"][:, h - 1]).sum()) for h in rule["ahead"]],
    )


def drain(mass, tap_, power):
    """The rate of change of the mass when the lifetime grows with it   [Tg/yr]."""
    now = CONFIG["feedback"]["at"] * TG
    return tap_ - mass / (TAU * (mass / now) ** power)


def feedback(table):
    """A puff, the whole rise from the inventories, and the day that people stop."""
    rule = CONFIG["feedback"]
    now = rule["at"] * TG
    power = 1 - TAU / rule["lifetime_of_a_puff"]
    years = np.arange(rule["years"] + 1)
    out = dict(power=power, puff=dict(years=years))
    for name, p in dict(fixed=0.0, moving=power).items():
        tap_ = jnp.full(rule["years"], now / TAU)
        run = lambda extra: march(
            lambda y, c: drain(y, c, p),  # noqa: B023
            jnp.asarray(now + extra),
            tap_,  # noqa: B023
        )[1]
        gone = np.asarray(run(rule["puff"]) - run(0.0)) / rule["puff"]
        out["puff"][name] = np.append(1.0, gone)
        out["puff"][f"{name}_time"] = float(-1 / np.log(gone[0]))

    human = (table.people + table.fires).loc[OLD : LAST - 1]
    start = table.ch4[OLD] * TG
    rise = dict(years=human.index, seen=table.ch4.loc[human.index].values)
    rise["human"] = human.values
    for name, p in dict(fixed=0.0, moving=power).items():
        nature = float(-drain(start, 0.0, p)) - human.iloc[0]
        tap_ = jnp.asarray(human.values + nature)
        level = march(lambda y, c: drain(y, c, p), jnp.asarray(start), tap_)[0] / TG  # noqa: B023
        rise[name] = np.asarray(level)
        rise[f"{name}_nature"] = nature
    out["rise"] = rise

    begin = table.ch4[LAST] * TG
    nature = rule["nature"]
    after = np.arange(1, rule["after"] + 1)
    stop = {}
    for name, p in dict(fixed=0.0, moving=power).items():
        level = march(
            lambda y, c: drain(y, c, p),  # noqa: B023
            jnp.asarray(begin),
            jnp.full(len(after), float(nature)),
        )[1]
        stop[name] = np.append(begin, level) / TG
    out["stop"] = dict(years=np.append(0, after), **stop, old=table.ch4[OLD])
    return out


if __name__ == "__main__":
    table = record()
    found = dict(
        constants=dict(tau=TAU, error=ERROR, tg=TG),
        taps=taps(table),
        forecast=forecast(table),
        backtest=backtest(table),
        feedback=feedback(table),
    )
    save("one_box", found)
    f = found["forecast"]
    print({k: v for k, v in found["taps"].items() if k in ("spells", "change")})
    print(
        {
            k: f[k]
            for k in (
                "tap",
                "settles",
                "lifetime",
                "lifetime_best",
                "kept",
                "rest",
                "off",
            )
        }
    )
    print(
        f["range"]["low"][[8, -1]],
        f["range"]["high"][[8, -1]],
        f["seen"][[8, -1]],
        f["says"]["box"][[8, -1]],
    )
    print(found["backtest"]["rms"], found["backtest"]["count"])
    g = found["feedback"]
    print(
        g["power"],
        g["puff"]["fixed_time"],
        g["puff"]["moving_time"],
        g["puff"]["moving"][[5, 12, 20]],
    )
    r = g["rise"]
    k = [100, 150, 200, 230, 250, 274]
    print(
        r["fixed_nature"],
        r["moving_nature"],
        [
            (
                r["years"][i],
                *(
                    round(float(v), 0)
                    for v in (r["seen"][i], r["fixed"][i], r["moving"][i])
                ),
            )
            for i in k
        ],
    )
    print(g["stop"]["fixed"][[5, 10, 20, 30]], g["stop"]["moving"][[5, 10, 20, 30, 50]])
