"""The numbers of tutorial 3.2: the ground, the lid, and the curves that say how fast a
plume opens, against 68 real releases."""

import numpy as np
from geophysix.surface_layer import momentum_correction
from grass import (
    ARCS,
    CONFIG as GRASS,
    HEIGHTS,
    LEVELS,
    air,
    profile,
    quantiles,
    releases,
    save,
    widths,
    wind_at,
)
from plumax.gauss_plume import (
    STABILITY_CLASSES,
    golder_stability_class,
)
from scipy.optimize import minimize
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LETTERS = "".join(STABILITY_CLASSES)
SOURCE, NOSE = GRASS["source"], GRASS["sampler"]


def roughness(d):
    """The roughness that fits the masts best on the releases with a strong wind."""
    windy = np.flatnonzero(d["speed"] >= CONFIG["windy"])
    tries = np.geomspace(*CONFIG["roughness"])

    def miss(z0):
        total = 0.0
        for k in windy:
            star, inverse = air(d["wind"][k], d["temperature"][k], z0)
            total += miss_of(d["wind"][k], star, inverse, z0)
        return total

    return float(tries[np.argmin([miss(z) for z in tries])]), len(windy)


def miss_of(wind, star, inverse, z0):
    law = np.log(LEVELS / z0) - momentum_correction(LEVELS * inverse)
    use = np.isfinite(wind) & (LEVELS >= GRASS["mast"]["from"])
    use &= LEVELS <= GRASS["mast"]["to"]
    return float(((wind - star / GRASS["mast"]["kappa"] * law)[use] ** 2).sum())


def upright(z, tall, source=SOURCE, lid=None, mirrors=0):
    """The share of the gas in each metre of height [1/m]: the bell, its image under the
    ground, and with a lid the images of both."""
    shifts = [0.0] if lid is None else 2 * lid * np.arange(-mirrors, mirrors + 1)
    return sum(norm.pdf(z, sign * source + s, tall) for s in shifts for sign in (-1, 1))


def felt(wind, tall):
    """The mean wind over a plume: each height counts as much as it has gas."""
    z = np.linspace(
        LEVELS[0], CONFIG["felt"]["to"] * tall + 1, CONFIG["felt"]["points"]
    )
    gas = upright(z, tall)
    return float((gas @ wind(z)) / gas.sum())


def heights(d, k):
    """How tall the plume must be at each arc for the gas that the samplers found."""
    wind, tries = wind_at(d["wind"][k]), np.geomspace(*CONFIG["tall"])
    share = upright(NOSE, tries)
    top = np.argmax(share)  # below it, a taller plume smells more at the samplers
    smell = share / np.array([felt(wind, s) for s in tries])
    out = []
    for a in range(len(ARCS)):
        part = d["under"][k, a] / 1000 / d["rate"][k]
        out.append(np.interp(-part, -smell[top:], tries[top:], np.nan, np.nan))
    return out


def vertical(d):
    """The shape of the gas with height at 100 m: exp(-(z/a)^s), with s = 2 for a bell."""
    rule, z = (
        CONFIG["vertical"],
        np.linspace(0, CONFIG["vertical"]["to"], CONFIG["vertical"]["points"]),
    )
    rows = []
    for k in np.flatnonzero(d["whole"]):
        held = profile(d["towers"][k])
        if held is None or held[-1] > rule["over"] * held.max():
            continue

        def miss(p, held=held):
            law = np.exp(p[0] - (HEIGHTS / np.exp(p[1])) ** np.exp(p[2]))
            return ((held / held.max() - law) ** 2).sum()

        best = minimize(miss, np.log(rule["start"]), method="Nelder-Mead")
        top, _, s = np.exp(best.x)
        tall = np.sqrt(
            np.trapezoid(held * HEIGHTS**2, HEIGHTS) / np.trapezoid(held, HEIGHTS)
        )
        rows.append(
            dict(
                run=str(d["runs"][k]),
                day=bool(d["day"][k]),
                power=s,
                gas=held / held.max() / top,
                tall=tall,
            )
        )
    day = np.array([r["day"] for r in rows])
    power = np.array([r["power"] for r in rows])
    shape = np.array([np.interp(z, HEIGHTS / r["tall"], r["gas"]) for r in rows])
    return dict(
        z=z,
        mean=shape.mean(0),
        likely=np.quantile(shape, GRASS["likely"], 0),
        power=dict(
            all=quantiles(power),
            day=quantiles(power[day]),
            night=quantiles(power[~day]),
        ),
        count=len(rows),
        rows=rows,
    )


def scores(ratio):
    """What the formula says over what was measured."""
    ratio = np.asarray(ratio)
    return dict(
        count=len(ratio),
        middle=float(np.exp(np.median(np.log(ratio)))),
        twofold=float(np.mean(np.abs(np.log(ratio)) <= np.log(2))),
        likely=np.quantile(ratio, GRASS["likely"]).tolist(),
    )


def lid():
    """The share of the gas that the formula puts over a lid, and the gas at the ground
    with a lid over the gas without one."""
    rule = CONFIG["lid"]
    x = np.geomspace(rule["from"], rule["far"], rule["points"])
    out = dict(x=x, height=rule["height"])
    for letter in rule["letters"]:
        tall = widths(letter, x)[1]
        plain = upright(0.0, tall, 0.0)
        closed = upright(0.0, tall, 0.0, rule["height"], rule["mirrors"])
        out[letter] = dict(
            over=2 * norm.sf(rule["height"] / tall), more=closed / plain, tall=tall
        )
    return out


if __name__ == "__main__":
    d = releases()
    z0, windy = roughness(d)
    both = [air(w, t, z0) for w, t in zip(d["wind"], d["temperature"], strict=True)]
    inverse = np.array([b[1] for b in both])
    letter = np.array([LETTERS[int(golder_stability_class(i, z0))] for i in inverse])
    rows = []
    for k in np.flatnonzero(d["whole"]):
        wind = wind_at(d["wind"][k])
        wide, tall = widths(letter[k], ARCS)
        own = heights(d, k)
        # mg/m3: with the wind at 10 m, and with the wind that the plume feels
        smell = 1000 * d["rate"][k] * upright(NOSE, tall)
        peak = smell / (np.sqrt(2 * np.pi) * wide)
        feels = np.array([felt(wind, s) for s in tall])
        ten = float(wind(CONFIG["high"]))
        rows.append(
            dict(
                run=str(d["runs"][k]),
                day=bool(d["day"][k]),
                letter=letter[k],
                length=1 / inverse[k] if inverse[k] else None,
                wide=d["wide"][k],
                tall=[None if np.isnan(v) else v for v in own],
                peak=d["peak"][k],
                says=peak / feels,
                says_ten=peak / ten,
                under=smell / feels / d["under"][k],
                wider=wide / d["wide"][k],
                taller=[
                    None if np.isnan(v) else t / v
                    for t, v in zip(tall, own, strict=True)
                ],
            )
        )
    pick = lambda name, here: np.concatenate(
        [np.array(r[name]) for r in rows if here(r)]
    )
    ratio = lambda name, here: pick(name, here) / pick("peak", here)
    everyone = lambda r: True
    by_letter = {}
    for m in LETTERS:
        here = lambda r, m=m: r["letter"] == m
        if sum(map(here, rows)) == 0:
            continue
        by_letter[m] = dict(
            releases=sum(map(here, rows)),
            peak=scores(ratio("says", here)),
            # a leak read from the gas on an arc is what was let out over this
            under=scores(pick("under", here)),
            wider=scores(pick("wider", here)),
            taller=scores([v for r in rows if here(r) for v in r["taller"] if v]),
        )
    by_arc = []
    for a in range(len(ARCS)):
        here = np.array([r["says"][a] / r["peak"][a] for r in rows])
        gas = np.array([r["under"][a] for r in rows])
        sun = np.array([r["day"] for r in rows])
        by_arc.append(
            dict(
                peak=scores(here),
                under=scores(gas),
                day=dict(peak=scores(here[sun]), under=scores(gas[sun])),
                night=dict(peak=scores(here[~sun]), under=scores(gas[~sun])),
            )
        )
    # what one letter more or less does to the gas at the samplers
    smells = lambda m: (
        upright(NOSE, widths(m, CONFIG["far"])[1]) / widths(m, CONFIG["far"])[0]
    )
    steps = [
        float(np.log(smells(b) / smells(a)))
        for a, b in zip(LETTERS[:-1], LETTERS[1:], strict=True)
    ]
    x = np.geomspace(*CONFIG["curve"])
    save(
        "ground",
        dict(
            arcs=ARCS,
            roughness=z0,
            windy=windy,
            far=x,
            curves={
                m: dict(zip(("wide", "tall"), widths(m, x), strict=True))
                for m in LETTERS
            },
            rows=rows,
            all=dict(
                peak=scores(ratio("says", everyone)),
                ten=scores(ratio("says_ten", everyone)),
                under=scores(pick("under", everyone)),
                wider=scores(pick("wider", everyone)),
                taller=scores([v for r in rows for v in r["taller"] if v]),
            ),
            letters=by_letter,
            by_arc=by_arc,
            step=np.exp(steps),
            vertical=vertical(d),
            lid=lid(),
        ),
    )
