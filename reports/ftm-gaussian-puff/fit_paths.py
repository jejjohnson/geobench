"""The numbers of tutorial 4.3: gusts with a memory, three ways to give them to the puffs,
and which of them waves as real plumes do."""

import numpy as np
from puffs import HERE, PLUME, quantiles, save
from plumax.gauss_puff import OUTurbulence, sample_ou_offsets
from scipy.linalg import solve_triangular
from scipy.optimize import curve_fit, minimize
from scipy.special import ndtr

import fit_axis as chapter3
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BURST, CHAPTER3 = chapter3.BURST, read_settings(PLUME / "fit_axis.py")


# ---- how long a gust lasts
def within_an_hour(span, hour):
    """What an hour says of a gust that lasts for `span` minutes, once the hour's mean is taken
    out: the minute at which 1/e is left, and the strength over the real one."""
    lag = np.arange(hour)
    table = np.exp(-np.abs(lag[:, None] - lag) / span)
    table = table - table.mean(0) - table.mean(1)[:, None] + table.mean()
    kept = np.array([np.diag(table, k).mean() for k in range(hour // 2)])
    return left_at(kept / kept[0]), np.sqrt(kept[0])


def left_at(kept):
    """Where a falling curve has 1/e left, by a straight line between two steps."""
    k = int(np.argmax(kept < np.exp(-1)))
    return k - 1 + (kept[k - 1] - np.exp(-1)) / (kept[k - 1] - kept[k])


def remembered():
    """How alike the wind across the mean is, one minute and a few later, in the hours at
    METEC with some wind; and how strong it is, over the mean wind."""
    rule = CONFIG["memory"]
    with np.load(HERE / "data/winds.npz") as file:
        speed, way = file["speed"].astype(float), np.radians(file["way"].astype(float))
    n = len(speed) // rule["hour"] * rule["hour"]
    hours = lambda s: s[:n].reshape(-1, rule["hour"])
    u, v = hours(speed * np.cos(way)), hours(speed * np.sin(way))
    mean = np.hypot(u.mean(1), v.mean(1))
    cross = (u * v.mean(1)[:, None] - v * u.mean(1)[:, None]) / mean[:, None]
    good = mean > rule["calm"]
    cross, mean = cross[good], mean[good]
    lags = np.arange(rule["lags"])
    kept = [(cross[:, : rule["hour"] - k] * cross[:, k:]).mean() for k in lags]
    kept = np.array(kept) / kept[0]
    minutes = left_at(kept)
    strong = cross.std(1) / mean
    # taking out the mean of an hour makes a gust look shorter and weaker than it is
    spans = np.linspace(*rule["spans"])  # minutes
    seen = np.array([within_an_hour(s, rule["hour"]) for s in spans])
    real = np.interp(minutes, seen[:, 0], spans)
    weaker = np.interp(real, spans, seen[:, 1])
    return dict(
        hours=len(mean),
        lags=lags,
        kept=kept,
        strong=quantiles(strong),
        minutes=minutes,
        real=real,
        weaker=weaker,
    )


# ---- how three kinds of gusts make the middle of a plume wave, over the distance x
def drift(x, keeps):
    """∫₀ˣ∫₀ˣ′ exp(−|s − s′|/ℓ) ds ds′ = 2ℓ min(x, x′) − ℓ² (1 − e⁻ˣ − e⁻ˣ′ + e^−|x − x′|)."""
    e = lambda v: np.exp(-v / keeps)
    less, apart = np.minimum.outer(x, x), np.abs(np.subtract.outer(x, x))
    return 2 * keeps * less - keeps**2 * (1 - np.add.outer(e(x), e(x)) + e(apart))


def alike(x, keeps):
    return np.exp(-np.abs(np.subtract.outer(x, x)) / keeps)


WAVES = {
    # no gust
    "straight": ((), lambda x: np.zeros((len(x), len(x)))),
    # a puff is moved once, when it is let go (plumax's OUTurbulence)
    "offset": (("swing", "keeps"), lambda x, s, l: s**2 * alike(x, l)),
    # a puff keeps the gust that it was let go with
    "own": (("gust", "keeps"), lambda x, g, l: g**2 * np.outer(x, x) * alike(x, l)),
    # every puff in the air feels the gust of the moment
    "shared": (("gust", "keeps"), lambda x, g, l: g**2 * drift(x, l)),
}


def mast_waves(strong, minutes):
    """The gusts that a mast measured, shared by every puff: nothing is learned from plumes, or only the strength."""
    keeps = minutes * 60 * CONFIG["made"]["wind"]
    WAVES["mast"] = ((), lambda x: strong**2 * drift(x, keeps))
    WAVES["slow"] = (("gust",), lambda x, g: g**2 * drift(x, keeps))
    return keeps


def covariance(x, kind, p):
    """The pin is off, the line is turned, a step isn't known better than τ, and the wave."""
    pin, step = p[:2]
    rest = pin**2 + CONFIG["turn"] ** 2 * np.outer(x, x) + step**2 * np.eye(len(x))
    return rest + WAVES[kind][1](x, *p[2:])


def surprise(series, kind, p):
    """−log p of every plume, in nats: the factor of the longest one holds all others."""
    far = max(series, key=lambda s: len(s["x"]))["x"]
    low = np.linalg.cholesky(covariance(far, kind, p) + CONFIG["jitter"] * np.eye(len(far)))
    count = np.array([len(s["x"]) for s in series])
    there = np.arange(len(far)) < count[:, None]
    y = np.zeros(there.shape)
    y[there] = np.concatenate([s["y"] for s in series])
    half = solve_triangular(low, y.T, lower=True).T * there
    size = (np.log(np.diag(low)) * there).sum(1)
    return 0.5 * (half**2).sum(1) + size + count / 2 * np.log(2 * np.pi)


def learn(series, kind):
    start = np.log([CONFIG["start"][k] for k in ("pin", "step", *WAVES[kind][0])])

    def miss(q):
        if np.any(np.abs(q) > CONFIG["bound"]):
            return 1e9
        try:
            return surprise(series, kind, np.exp(q)).mean()
        except np.linalg.LinAlgError:
            return 1e9

    return np.exp(minimize(miss, start, method="Nelder-Mead", options=CONFIG["search"]).x)


def judge(train, test):
    out = {}
    for kind, (names, _) in WAVES.items():
        p = learn(train, kind)
        named = dict(zip(("pin", "step", *names), p, strict=True))
        out[kind] = named | dict(nats=surprise(test, kind, p))
    return out


def ahead(one, other, place):
    """By how many nats a plume one kind of gust is ahead of another, and the range of it over
    landfills drawn again."""
    gain = other - one
    sites = np.unique(place, return_inverse=True)[1]
    total, count = np.bincount(sites, gain), np.bincount(sites)
    rng = np.random.default_rng(CONFIG["redraws"]["seed"])
    pick = rng.integers(len(total), size=(CONFIG["redraws"]["count"], len(total)))
    return dict(mean=gain.mean(), likely=quantiles(total[pick].sum(1) / count[pick].sum(1)))


# ---- pictures made of puffs with random gusts
def gusts(rng, strong, keeps, times, count):
    """Gusts along and across the wind   [m/s], from plumax's exact step of Ornstein and
    Uhlenbeck's process: shape (count, 2, times)."""
    rule = OUTurbulence(strong * np.sqrt(2 / keeps), keeps)
    return np.array([sample_ou_offsets(rule, times, rng) for _ in range(count)])


def made(kind, gust, keeps, width, count, rng):
    """Pictures of the burst pipeline, in kg/m2, from puffs in a steady wind with gusts.

    gust: its strength over the wind; keeps: the way that the wind goes in its memory   [m].
    """
    rule, size, cells = CONFIG["made"], BURST["size"], BURST["cells"]
    wind, every = rule["wind"], rule["every"]
    last = rule["before"] * cells[1] * size / wind
    times = np.arange(0, last, every)  # the first puff is the oldest
    age = last - times - every / 2
    rush = gusts(rng, gust * wind, keeps / wind, times, count)
    if kind == "shared":  # the same gust moves all puffs in the air
        moved = np.cumsum(rush[..., ::-1], -1)[..., ::-1] * every - rush * every / 2
    elif kind == "own":
        moved = rush * age
    else:
        moved = np.zeros_like(rush)
    far, aside = wind * age + moved[:, 0], moved[:, 1]
    wide = width(np.maximum(wind * age, size / 2))
    gas = np.empty((count, *cells))
    mass = BURST["rate"] / 3600 * every / size**2
    for k in range(count):
        inside = lambda at, n, zero: np.diff(
            ndtr(((np.arange(n + 1) - zero) * size - at[:, None]) / wide[:, None]), axis=1
        )
        across, along = (
            inside(aside[k], cells[0], BURST["source"][0]),
            inside(far[k], cells[1], BURST["source"][1]),
        )
        gas[k] = mass * across.T @ along
    return gas


def told(gas, x):
    """What pictures say: the widths, the thickest gas, how alike one is to the mean, and how
    many it takes."""
    start = int(BURST["source"][1]) + 1
    gas = gas[:, :, start:]
    burst = chapter3.split(gas, x)
    mean, at = gas.mean(0), np.searchsorted(x, CONFIG["mean"]["at"])
    flat = gas.reshape(len(gas), -1)
    rng = np.random.default_rng(CONFIG["mean"]["seed"])
    off = []
    there = slice(at - CONFIG["mean"]["beside"], at + CONFIG["mean"]["beside"] + 1)
    full = mean[:, there].mean(1)
    for n in CONFIG["mean"]["counts"]:
        few = np.array(
            [
                gas[rng.choice(len(gas), n, replace=False)][:, :, there].mean((0, 2))
                for _ in range(CONFIG["mean"]["tries"])
            ]
        )
        # the few are among the pictures of the mean: the same for a mean of endless pictures
        shared = np.sqrt(1 - n / len(gas))
        off.append(np.sqrt(((few - full) ** 2).sum(1) / (full**2).sum()) / shared)
    return dict(
        picture=burst["picture"],
        sway=burst["sway"],
        mean=burst["mean"],
        peak=np.median(gas.max(1), 0) / mean.max(0),
        alike=quantiles([np.corrcoef(f, mean.ravel())[0, 1] for f in flat]),
        off=[quantiles(o) for o in off],
    )


def clumps(gas, x):
    """How uneven the gas per metre is: the scatter of its log around a straight line, for
    every plume with enough steps."""
    rule, out = CONFIG["clumps"], []
    for g in gas:
        use = (x >= rule["from"]) & (x <= rule["to"]) & (g > 0)
        if use.sum() >= rule["fewest"]:
            log = np.log(g[use])
            out.append(np.std(log - np.polyval(np.polyfit(x[use], log, 1), x[use])))
    return np.array(out)


if __name__ == "__main__":
    size, start = BURST["size"], int(BURST["source"][1])
    burst = np.load(PLUME / "fits/blowout.npz")["gas"]
    x = (np.arange(burst.shape[2] - start - 1) + 1.5) * size
    eddies = told(burst, x)
    memory = remembered()
    gust = memory["strong"][1]
    keeps = mast_waves(gust, memory["minutes"])
    law = lambda x: gust * np.sqrt(np.diag(drift(x, keeps)))
    print(
        "mast",
        memory["hours"],
        memory["strong"],
        memory["minutes"],
        keeps,
        law(np.array([500.0, 1000, 2000, 4000])),
    )

    every = CONFIG["every"]
    mass, middle, wide = chapter3.across(burst[:, :, start + 1 :])
    world = chapter3.waves(
        mass[:, ::every], middle[:, ::every], wide[:, ::every], x[::every], CHAPTER3["real"]
    )
    d = np.load(PLUME / "data/landfills.npz")
    steps = (chapter3.STEPS[:-1] + chapter3.STEPS[1:]) / 2
    use, one = steps > 0, d["pins"] == 1
    part = lambda name: d[name][one][:, use]
    real = chapter3.waves(part("gas"), part("middle"), part("wide"), steps[use], CHAPTER3["real"])
    place = np.array([d["site"][one][s["who"]] for s in real])
    half = [np.flatnonzero(place % 2 == w) for w in (0, 1)]
    pick = lambda w: [real[k] for k in half[w]]
    learned = [judge(pick(0), pick(1)), judge(pick(1), pick(0)), judge(world[::2], world[1::2])]
    everyone = np.concatenate([place[half[1]], place[half[0]]])
    nats = {k: np.concatenate([learned[0][k]["nats"], learned[1][k]["nats"]]) for k in WAVES}
    real_ahead = {k: ahead(nats["shared"], nats[k], everyone) for k in WAVES if k != "shared"}
    world_ahead = {
        k: ahead(
            learned[2]["shared"]["nats"],
            learned[2][k]["nats"],
            np.arange(len(learned[2][k]["nats"])),
        )
        for k in WAVES
        if k != "shared"
    }
    kept = [{k: {n: v for n, v in q.items() if n != "nats"} for k, q in l.items()} for l in learned]
    for k in kept:
        print({a: {n: round(float(v), 2) for n, v in b.items()} for a, b in k.items()})
    print("real ahead", real_ahead, "\nworld ahead", world_ahead)

    # how alike the plume's middle is some minutes later, if all puffs share the gusts
    span, until = memory["real"], CONFIG["mean"]["at"] / CONFIG["made"]["wind"] / 60
    t = np.arange(CONFIG["again"]["every"] / 2, until, CONFIG["again"]["every"])
    still = lambda lag: np.exp(-np.abs(t[:, None] - t + lag) / span).mean()
    again = [[lag, still(lag) / still(0)] for lag in CONFIG["again"]["minutes"]]
    print("again", again)

    # how much depends on the memory, and on how far a plume can be followed
    ladder = []
    for far in CONFIG["memories"]:
        WAVES["fixed"] = (("gust",), lambda x, g, far=far: g**2 * drift(x, far))
        back = [surprise(pick(1 - w), "fixed", learn(pick(w), "fixed")) for w in (0, 1)]
        ladder.append(dict(memory=far, **ahead(nats["shared"], np.concatenate(back), everyone)))
    del WAVES["fixed"]
    print("ladder", [(q["memory"], round(q["mean"], 2)) for q in ladder])
    cut = []
    for far in CONFIG["cuts"]:
        short = [
            {k: v[s["x"] <= far] if k in ("x", "y") else v for k, v in s.items()} for s in world
        ]
        loss = [surprise(short[1::2], k, learn(short[::2], k)).mean() for k in ("shared", "offset")]
        cut.append(dict(far=far, behind=loss[1] - loss[0]))
    print("cut", cut)
    best = learned[2]["shared"]
    marks = np.array(CONFIG["marks"])
    swings = dict(
        at=marks,
        law=law(marks),
        corrected=gust
        / memory["weaker"]
        * np.sqrt(np.diag(drift(marks, keeps * memory["real"] / memory["minutes"]))),
        winner=best["gust"] * np.sqrt(np.diag(drift(marks, best["keeps"]))),
        sway=np.interp(marks, x, eddies["sway"]),
        mean=np.interp(marks, x, eddies["mean"]),
    )
    print({k: np.round(v).tolist() for k, v in swings.items()}, memory["real"], memory["weaker"])

    rule = CONFIG["made"]
    near, degree = rule["width"]
    fit = np.polyfit(np.log(x[:near]), np.log(eddies["picture"][:near]), degree)
    width = lambda v: np.exp(np.polyval(fit, np.log(np.clip(v, x[0], x[-1]))))
    rng = np.random.default_rng(rule["seed"])
    pictures = {k: made(k, gust, keeps, width, rule["count"], rng) for k in ("shared", "own")}
    ways = {"eddies": eddies} | {k: told(g, x) for k, g in pictures.items()}
    at = [16, 33, 66, 132]
    for k, w in ways.items():
        print(
            k,
            "width",
            np.round(w["picture"][at]),
            "sway",
            np.round(w["sway"][at]),
            "mean",
            np.round(w["mean"][at]),
            "peak",
            np.round(w["peak"][at], 1),
            "alike",
            np.round(w["alike"], 2),
            "off",
            np.round([o[1] for o in w["off"]], 2),
        )
    line = {k: g[:, :, start + 1 :].sum(1) for k, g in ({"eddies": burst} | pictures).items()}
    rough = {k: quantiles(clumps(v, x)) for k, v in line.items()}
    rough["real"] = quantiles(clumps(part("gas"), steps[use]))
    pairs = burst[:, :, start + 1 :].sum(1)
    pairs = pairs[:, : pairs.shape[1] // 2 * 2].reshape(len(pairs), -1, 2).mean(2)
    rough["coarse"] = quantiles(clumps(pairs, x[: 2 * pairs.shape[1] : 2] + size / 2))
    print("clumps", rough)
    at = CONFIG["mean"]["at"]
    thin = lambda w: {k: np.asarray(w[k])[::every] for k in ("picture", "sway", "mean", "peak")}
    shown = CONFIG["made"]["shown"]
    save(
        "paths",
        dict(
            memory=memory,
            keeps=keeps,
            x=x[::every],
            law=law(x[::every]),
            default=OUTurbulence().stationary_std,
            again=again,
            swings=swings,
            ladder=ladder,
            cut=cut,
            ways={k: thin(w) | dict(alike=w["alike"], off=w["off"]) for k, w in ways.items()},
            learned=kept,
            plumes=[len(everyone), len(np.unique(everyone))],
            ahead=dict(real=real_ahead, world=world_ahead),
            clumps=rough,
            counts=CONFIG["mean"]["counts"],
            at=at,
        ),
    )
    chosen = ("eddies", burst), *pictures.items()
    np.savez_compressed(
        HERE / "fits/pictures.npz",
        **{k: g[:shown].astype("float32") for k, g in chosen},
        **{f"{k}_mean": g.mean(0).astype("float32") for k, g in chosen},
    )
