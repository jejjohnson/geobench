"""The numbers of tutorial 3.5: sums of plumes, lines, areas and a source that moves, and
how wide real plumes are where they leave a landfill."""

import numpy as np
from grass import HERE, quantiles, save, widths
from plumax.gauss_plume import BRIGGS_DISPERSION_PARAMS
from scipy.optimize import minimize
from scipy.special import erf

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STEPS = np.arange(*read_settings(HERE / "fetch_landfills.py")["steps"])


def column(wide, y, size=0.0):
    """The share of the gas over the ground in each metre across the wind   [m-1]."""
    if size == 0:
        return np.exp(-0.5 * (y / wide) ** 2) / (np.sqrt(2 * np.pi) * wide)
    edge = lambda v: erf(v / (np.sqrt(2) * wide))
    return 0.5 * (edge(y + size / 2) - edge(y - size / 2)) / size


def smell(letter, x, y, size=0.0):
    """C U / Q at the ground, of a point on the ground or of a line across the wind   [m-2]."""
    wide, tall = widths(letter, x)
    return np.where(x > 0, column(wide, y, size) * np.sqrt(2 / np.pi) / tall, 0.0)


def nodes(count, size, rule):
    """Places and weights along one side: the middles of equal pieces, or Gauss's."""
    if rule == "gauss":
        at, weight = np.polynomial.legendre.leggauss(count)
        return at * size / 2, weight / 2
    return (np.arange(count) + 0.5) / count * size - size / 2, np.full(count, 1 / count)


def square(letter, x, y, size):
    """A square field: strips, one behind the other, x from its middle."""
    at, weight = nodes(CONFIG["strips"], size, "gauss")
    return sum(
        w * smell(letter, x - a, y, size) for a, w in zip(at, weight, strict=True)
    )


def like_a_point():
    """What a leak is read as by a nose in the middle of the plume, if a field is taken for
    a point in its middle, against the distance in sizes of the field."""
    far = np.geomspace(*CONFIG["far"])
    out = dict(far=far)
    for letter in CONFIG["letters"]:
        rows = {}
        for size in CONFIG["sizes"]:
            x = far * size
            rows[str(size)] = square(letter, x, 0.0, size) / smell(letter, x, 0.0)
        out[letter] = rows
    near = {}
    for letter in CONFIG["letters"]:
        for size in CONFIG["sizes"]:
            bad = np.abs(out[letter][str(size)] - 1) > CONFIG["near"]
            near[f"{letter}{size}"] = float(far[np.flatnonzero(bad)[-1] + 1])
    return out | dict(near=near)


def points():
    """How far a sum of n points across the wind is from the line, at its worst place."""
    size, letter, out = CONFIG["line"], CONFIG["letter"], {}
    for x in CONFIG["line_at"]:
        wide = float(widths(letter, x)[0])
        y = np.linspace(-size / 2, size / 2, CONFIG["dense"])
        exact = column(wide, y, size)
        row = dict(wide=wide)
        for rule in ("equal", "gauss"):
            row[rule] = []
            for n in CONFIG["counts"]:
                at, weight = nodes(n, size, rule)
                said = sum(
                    w * column(wide, y - a) for a, w in zip(at, weight, strict=True)
                )
                row[rule].append(float(np.abs(said - exact).max() / exact.max()))
        out[str(int(x))] = row
    return dict(counts=CONFIG["counts"], rows=out)


def camera():
    """A satellite's rate of a field: gas in the mask, over the root of its area, with a wind
    that was learned on points."""
    rule = CONFIG["camera"]
    step = rule["pixel"]
    x, y = (
        np.arange(rule["from"], rule["to"], step) + step / 2,
        np.arange(-rule["side"], rule["side"], step) + step / 2,
    )
    along, over = np.meshgrid(x, y)

    def read(size, rate):
        gas = np.zeros_like(along)
        for a, w in zip(
            *(nodes(rule["strips"], size, "gauss") if size else ([0.0], [1.0])),
            strict=True,
        ):
            near = np.maximum(along - a, 1.0)
            wide = np.hypot(widths(CONFIG["letter"], near)[0], step / 2)
            gas += np.where(along > a, w * column(wide, over, size), 0)
        gas *= rate / 3600 / rule["wind"]
        mask = gas > rule["least"]
        return (
            gas[mask].sum() * step**2 / np.sqrt(mask.sum() * step**2)
            if mask.any()
            else 0.0
        )

    rates = np.array(rule["rates"])
    # the wind that makes points right. It depends on the reading, not on the real rate,
    # since that is what nobody knows
    points_ = np.array([read(0, q) for q in rates])
    wind = rates / 3600 / points_
    out = dict(rates=rates, wind=wind)
    for size in rule["sizes"]:
        seen = np.array([read(size, q) for q in rates])
        out[str(size)] = seen * np.interp(seen, points_, wind) * 3600 / rates
    return out


def real():
    """How wide plumes are over their distance from the source that somebody pinned."""
    d = np.load(HERE / "data/landfills.npz")
    middle, one = (STEPS[:-1] + STEPS[1:]) / 2, d["pins"] == 1
    use = (middle > CONFIG["real"]["from"]) & (middle < CONFIG["real"]["to"])
    x, wide = middle[use], d["wide"][one][:, use]
    here = x > 0
    at_pin = wide[:, np.argmin(np.abs(x))]
    # only plumes that we can follow all the way: else the small ones drop out on the way
    followed = np.isfinite(wide[:, here]).all(1)
    rows = np.nanquantile(wide[followed], [0.1, 0.5, 0.9], 0)

    def says(p):
        at_source, a = np.exp(p)
        return np.sqrt(at_source**2 + (a * x[here] / np.sqrt(1 + 1e-4 * x[here])) ** 2)

    miss = lambda p: np.sum(np.log(says(p) / rows[1][here]) ** 2)
    best = minimize(miss, np.log(CONFIG["real"]["start"]), method="Nelder-Mead").x
    many = d["pins"]
    return dict(
        x=x,
        wide=rows,
        followed=int(followed.sum()),
        at_pin=quantiles(at_pin[np.isfinite(at_pin)]),
        fit=dict(
            source=float(np.exp(best[0])),
            opens=float(np.exp(best[1])),
            says=says(best),
            x=x[here],
        ),
        side=float(np.sqrt(12) * np.exp(best[0])),
        count=int(one.sum()),
        pins=[int((many == n).sum()) for n in (1, 2, 3)],
        apart=quantiles(d["apart"][many == 2]),
        gaps=np.sort(d["apart"][many == 2]),
        pixel=quantiles(d["pixel"]),
        sites=len(np.unique(d["site"])),
    )


if __name__ == "__main__":
    curves = {}
    x = np.geomspace(*CONFIG["curve"])
    for m in BRIGGS_DISPERSION_PARAMS:
        wide, tall = widths(m, x)
        curves[m] = dict(wide=wide, tall=tall)
    out = dict(
        point=like_a_point(),
        points=points(),
        camera=camera(),
        real=real(),
        x=x,
        curves=curves,
    )
    save("sources", out)
    print(out["point"]["near"])
    print(
        {
            k: (round(v["wide"]), np.round(v["equal"], 4), np.round(v["gauss"], 4))
            for k, v in out["points"]["rows"].items()
        }
    )
    print({k: np.round(v, 2) for k, v in out["camera"].items()})
    r = out["real"]
    print(
        {k: r[k] for k in ("side", "count", "pins", "apart", "pixel", "sites")},
        r["fit"]["source"],
        r["fit"]["opens"],
    )
    print(r["followed"], r["at_pin"], np.round(r["wide"][:, ::4]), r["x"][::4])
