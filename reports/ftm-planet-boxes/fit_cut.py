"""31.5: what a cut buys, in ppb, in watts, in degrees and in years."""

import jax
import jax.numpy as jnp
import numpy as np
from geobench.tutorials.settings import read_settings

from fit_one_box import CONFIG as ONE, backtest, tap
from planet import TAU, TG, march, record, save, span


CONFIG = read_settings(__file__)
AIR = CONFIG["air"]["mass"] / CONFIG["air"]["mole"]  # mol
CO2, WARM, METHANE = CONFIG["co2"], CONFIG["warming"], CONFIG["methane"]
PER_KG = {  # W/m2 for a kilogram in the air
    "co2": CO2["push"] / (AIR * CO2["mole"] * 1e-9),
    "methane": sum(METHANE["push"].values()) / (AIR * METHANE["mole"] * 1e-9),
}
LIFE = ONE["feedback"]["lifetime_of_a_puff"]
POWER = 1 - TAU / LIFE


def left(years):
    """The share of a puff of each gas that's still in the air."""
    shares, times = CO2["shares"], CO2["times"]
    co2 = shares[0] + sum(
        a * np.exp(-years / t) for a, t in zip(shares[1:], times, strict=True)
    )
    return dict(co2=co2, methane=np.exp(-years / LIFE))


def warmed(push, dt, sizes=WARM["sizes"], times=WARM["times"]):
    """The warming from a push that changes with time, a box of heat for each delay   [°C]."""
    total = np.zeros(push.shape)
    for size, time in zip(sizes, times, strict=True):
        kept = np.exp(-dt / time)
        at = np.zeros(push.shape[:-1])
        for k in range(1, push.shape[-1]):
            middle = (push[..., k - 1] + push[..., k]) / 2
            at = at * kept + size * middle * (1 - kept)
            total[..., k] += at
    return total


def tonne():
    """One kilogram of each gas: the push, what it adds up to, and the warming."""
    dt = CONFIG["dt"]
    years = np.arange(0, CONFIG["until"] + dt / 2, dt)
    push = {k: PER_KG[k] * v for k, v in left(years).items()}
    added = {
        k: np.append(0, np.cumsum((v[1:] + v[:-1]) / 2) * dt) for k, v in push.items()
    }
    heat = {k: warmed(v, dt) for k, v in push.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        gwp = added["methane"] / added["co2"]
        gtp = heat["methane"] / heat["co2"]
    at = [int(round(h / dt)) for h in CONFIG["horizons"]]
    step = int(round(1 / dt))
    return dict(
        years=years[::step],
        left={k: v[::step] for k, v in left(years).items()},
        push={k: v[::step] for k, v in push.items()},
        heat={k: v[::step] for k, v in heat.items()},
        gwp=np.append(PER_KG["methane"] / PER_KG["co2"], gwp[step::step]),
        gtp=gtp[step::step],
        table=dict(
            horizons=CONFIG["horizons"],
            gwp=gwp[at],
            gtp=gtp[at],
            ipcc=CONFIG["ipcc"],
            co2=added["co2"][at],
        ),
    )


def flows():
    """The same warming-weighted tap of each gas, kept open for a century."""
    dt = 1.0
    years = np.arange(0, CONFIG["until"] + 1)
    share = left(years)
    opened = np.where(years < CONFIG["tap"]["open"], 1.0, 0.0)  # kg a year, then none
    weight = dict(co2=CONFIG["ipcc"]["gwp"][-1], methane=1.0)
    out = dict(years=years)
    for gas, kept in share.items():
        held = np.convolve(opened * weight[gas], kept)[: len(years)]
        heat = warmed(PER_KG[gas] * held, dt)
        out[gas] = heat / CONFIG["tap"]["scale"]
    top = max(out["co2"].max(), out["methane"].max())
    out["co2"], out["methane"] = out["co2"] / top, out["methane"] / top
    return out


def paths(table):
    """Hold, cut or stop: the level, the push and the warming until the end of the
    century, with what we don't know."""
    rule = CONFIG["cut"]
    rng = np.random.default_rng(CONFIG["seed"])
    first = rule["from"]
    years = np.arange(first, rule["until"] + 1)
    count = len(years)
    begin = float(table.ch4[first]) * TG
    now = float(tap(table.ch4, TAU).loc[rule["now"][0] : rule["now"][1]].mean())
    # the level is a mean over a year, so its step to the next one feels the tap halfway
    half = years + 0.5
    ramp = np.clip((half - first) / (rule["by"] - first), 0, 1)
    human = rule["human"]
    worlds_ = {}
    for name, share in rule["worlds"].items():
        worlds_[name] = now - human * share * ramp

    more = (1 + rule["rise"]["rate"]) ** (
        np.minimum(half, rule["rise"]["until"]) - first
    ) - 1
    worlds_["rise"] = now + human * more

    def level(come, tau, power):
        flow = lambda y, c: c[0] - y / (c[1] * (y / begin) ** c[2])
        fixed = jnp.ones(count)
        mass = march(
            flow, jnp.asarray(begin), (jnp.asarray(come), tau * fixed, power * fixed)
        )[1]
        return np.append(begin, mass[:-1]) / TG

    # the lifetime that today's tap was read with is that of the level of those years
    usual = float(table.ch4.loc[rule["now"][0] : rule["now"][1]].mean())
    at_now = lambda tau: tau * (begin / TG / usual) ** POWER
    push_of = sum(METHANE["push"].values())
    out = dict(years=years, now=now, human=human, worlds={})
    middle = {k: level(v, at_now(TAU), POWER) for k, v in worlds_.items()}
    still = level(worlds_["hold"], at_now(TAU), 0.0)
    plain = level(worlds_["pledge"], at_now(TAU), 0.0)
    out["plain"] = dict(hold=still, pledge=plain)
    tries = CONFIG["tries"]
    taus = TAU + rule["lifetime_error"] * rng.normal(size=tries)
    powers = POWER + rule["power_error"] * rng.normal(size=tries)
    pushes = push_of * np.exp(rule["push_error"] * rng.normal(size=tries))
    sense = np.exp(rule["warming_error"] * rng.normal(size=tries))
    humans = human + rule["human_error"] * rng.normal(size=tries)
    fast = jnp.asarray(np.array([at_now(t) for t in taus]))

    def some(change):
        nows = now + begin * (1 / np.asarray(fast) - 1 / at_now(TAU))
        come = nows[:, None] + humans[:, None] / human * change
        flow = lambda y, c: c[0] - y / (c[1] * (y / begin) ** c[2])
        one = lambda e, t, p: march(
            flow, jnp.asarray(begin), (e, t * jnp.ones(count), p * jnp.ones(count))
        )[1]
        mass = np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(come), fast, powers))
        return np.c_[np.full(tries, begin), mass[:, :-1]] / TG

    hold = some(worlds_["hold"] - now)
    for name, path in worlds_.items():
        drop = middle[name] - middle["hold"]
        cold = warmed(push_of * drop, 1.0)
        many = some(path - now)
        spread = warmed(pushes[:, None] * (many - hold), 1.0) * sense[:, None]
        out["worlds"][name] = dict(
            tap=worlds_[name],
            level=middle[name],
            range=span(many),
            push=push_of * drop,
            cooler=cold,
            cooler_range=span(spread),
        )
        if name == "pledge":
            kept = spread
    out["against_rise"] = dict(
        mid=out["worlds"]["pledge"]["cooler"] - out["worlds"]["rise"]["cooler"],
        range=span(kept - spread),
    )
    return out


def seen(table, out):
    """When would the air itself show the cut? Once the gap is larger than what our best
    forecasts of 31.1 are usually off by, without any cut."""
    rule = CONFIG["seen"]
    ahead = list(range(1, rule["ahead"] + 1))
    off = np.array(backtest(table, ahead)["rms"]["rising"])
    gap = {
        k: (out["worlds"][k]["level"] - out["worlds"]["hold"]["level"])[1:][: len(off)]
        for k in ("pledge", "half")
    }
    years = out["years"][1:][: len(off)]
    first = {k: int(years[np.argmax(-v > rule["sure"] * off)]) for k, v in gap.items()}
    return dict(years=years, off=off, gap=gap, first=first)


def leak():
    """One station that leaks all year, in the coin of CO2."""
    rule = CONFIG["leak"]
    tonnes = rule["rate"] * 8766 / 1000
    return dict(
        rate=rule["rate"],
        car=rule["car"],
        tonnes=tonnes,
        level=tonnes * 1e-6 / TG * LIFE,
        co2=[tonnes * g for g in CONFIG["ipcc"]["gwp_fossil"]],
        cars=[tonnes * g / rule["car"] for g in CONFIG["ipcc"]["gwp_fossil"]],
    )


if __name__ == "__main__":
    table = record()
    found = dict(tonne=tonne(), flows=flows(), paths=paths(table), leak=leak())
    found["seen"] = seen(table, found["paths"])
    found["push_now"] = {
        k: float(table[f"erf_ch4_{k}"][CONFIG["cut"]["from"]])
        for k in ("p05", "p50", "p95")
    }
    save("cut", found)
    t = found["tonne"]["table"]
    print(np.round(t["gwp"], 1), np.round(t["gtp"], 1), t["co2"], found["leak"])
    p = found["paths"]
    k = [5, 10, 15, 25, 50, 75]
    print(p["now"])
    for n, w in p["worlds"].items():
        r = w["cooler_range"]
        print(
            n,
            np.round(w["level"][k]),
            np.round(w["push"][k], 3),
            np.round(w["cooler"][k], 3),
            np.round(r["low"][k], 3),
            np.round(r["high"][k], 3),
        )
    print(np.round(p["plain"]["hold"][k]), np.round(p["plain"]["pledge"][k]))
    a = p["against_rise"]
    print(a["mid"][k], a["range"]["low"][k], a["range"]["high"][k])
    print(found["seen"], found["push_now"])
    f = found["flows"]
    print(
        np.round(f["co2"][::20], 2),
        np.round(f["methane"][::20], 2),
        found["tonne"]["gwp"][:3],
    )
