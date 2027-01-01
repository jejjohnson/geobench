"""The numbers of 19.5: plumes that the edge cuts, that a blind strip breaks, and that
share their gas with a second leak."""

import json

import numpy as np
from balance import (
    HERE,
    LEARN,
    MADE,
    SOURCE,
    Ground,
    Plumes,
    beside,
    cone,
    distance,
    draw_mask,
    leaks,
    line,
    mass_and_length,
    own_outline,
    published_mask,
    readings,
    save,
    spread,
    through_lines,
)
from fit_mass import HOUR

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WINDS = json.loads((HERE / "fits/wind.json").read_text())["fits"]
LINES = json.loads((HERE / "fits/lines.json").read_text())


def rate(wind, name, mass, long):
    """kg/h from a mass, its length and the wind at 10 m."""
    return HOUR * line(WINDS[name]["linear"], wind) * mass / long


def downwind(mask, size):
    """The pieces of a mask that touch the source, and those that lie downwind of it, in
    a cone around the wind."""
    names, count = touching_groups(mask)
    there = cone(mask.shape, size, CONFIG["cone"])
    keep = beside(mask, SOURCE)
    for n in range(1, count + 1):
        piece = names == n
        if there[piece].mean() > 0.5:
            keep |= piece
    return keep


def by_lines(reading, mask, ground, wind, seen):
    """kg/h through each column of `seen`, with the share of the wind at 10 m that gas
    so far from its leak moves with (19.3), learned from the plumes of 19.4's fit."""
    return (
        through_lines(reading, mask, ground)[seen]
        * wind
        * HOUR
        / np.array(LINES["learned"])[seen]
    )


def cut(reading, ground, wind, edge):
    """kg/h of a plume when the picture ends so many metres from the leak, with each
    length and with lines, and the mask."""
    way = (np.arange(reading.shape[1]) - SOURCE[1]) * ground.size
    part = reading[:, way <= edge]
    mask = draw_mask(part, ground)
    out = {
        n: rate(wind, n, mass, long)
        for n, (mass, long) in mass_and_length(part, mask, ground).items()
    }
    rule = CONFIG["lines"]
    # up to the end of the mask, as in 19.3
    last = way[np.flatnonzero(mask.any(0))[-1]] if mask.any() else 0
    seen = np.flatnonzero((way >= rule["gap"]) & (way <= min(last, rule["to"])))
    through = by_lines(part, mask, ground, wind, seen)
    out["lines"] = float(through.mean()) if len(seen) else 0.0
    return out, mask


def edges(ground, plumes, sizes, some):
    """The leak over the truth when the picture ends at some distance."""
    out = {e: {} for e in CONFIG["edges"]}
    for i, (_, reading) in enumerate(readings(plumes, ground, sizes)):
        if i not in some:
            continue
        for e, of in out.items():
            for n, q in cut(reading, ground, plumes.wind[i], e)[0].items():
                of.setdefault(n, []).append(q / sizes[i])
    return [
        # a mask that ends before the first line gives nothing
        dict(edge=e, of={n: spread(np.maximum(v, 1e-3)) for n, v in of.items()})
        for e, of in out.items()
    ]


def hide(reading, way, wide):
    """A picture with a strip in which nothing can be seen."""
    dark = (way >= CONFIG["blind"]["from"]) & (way < CONFIG["blind"]["from"] + wide)
    return np.where(dark, 0, reading), dark


def broken(reading, ground, wind, wide):
    """kg/h of a plume with a blind strip, in three ways, and the masks."""
    way = (np.arange(reading.shape[1]) - SOURCE[1]) * ground.size
    part, dark = hide(reading, way, wide)
    every = draw_mask(part, ground, near=None) & ~dark
    first, all_of_it = beside(every, SOURCE), downwind(every, ground.size)
    mass, long = mass_and_length(part, first, ground)["circle"]
    whole, far = mass_and_length(part, all_of_it, ground)["circle"]
    hidden = float((dark & (way <= far)).sum() * ground.size)
    return dict(
        first=rate(wind, "circle", mass, long),
        naive=rate(wind, "circle", whole, far),
        mended=rate(wind, "circle", whole, far - hidden),
    ), dict(first=first, all=all_of_it, every=every, dark=dark, reading=part)


def all_gas(gas, parts, ground, wind):
    """kg/h of a plume with a blind strip if we saw all the gas outside it, without
    desert or mask: as far as the first piece goes, and as far as all pieces go."""
    way, along = distance(gas.shape, SOURCE, ground.size)
    gas = np.where(parts["dark"], 0, gas)
    out = {}
    for n in ("first", "all"):
        far = mass_and_length(gas, parts[n], ground)["circle"][1]
        hidden = float((parts["dark"] & (along[0] <= far)).sum() * ground.size)
        hidden = hidden if n == "all" else 0
        mass = gas[way <= far].sum() * ground.kg
        out[f"gas of {n}"] = rate(wind, "circle", mass, far - hidden)
    return out


def strips(ground, plumes, sizes, some):
    """The leak over the truth for blind strips of some widths."""
    out = {w: {} for w in CONFIG["blind"]["wide"]}
    for i, (gas, reading) in enumerate(readings(plumes, ground, sizes)):
        if i not in some:
            continue
        for w, of in out.items():
            wind = plumes.wind[i]
            found, parts = broken(reading, ground, wind, w)
            found |= all_gas(gas, parts, ground, wind)
            for n, q in found.items():
                of.setdefault(n, []).append(q / sizes[i])
    return [
        dict(wide=w, of={n: spread(v) for n, v in of.items()}) for w, of in out.items()
    ]


def pair(first, second):
    """The gas of two leaks: the second starts further downwind, and to one side."""
    down, side = (round(CONFIG["second"][k] / MADE["size"]) for k in ("at", "aside"))
    moved = np.zeros_like(second)
    moved[side:, down:] = second[: second.shape[0] - side, : second.shape[1] - down]
    return first + moved


def apart(reading, ground, wind):
    """kg/h of two leaks that share one mask: everything given to the first, and lines
    before and behind the second one."""
    way = (np.arange(reading.shape[1]) - SOURCE[1]) * ground.size
    at, gap = CONFIG["second"]["at"], CONFIG["lines"]["gap"]
    mask = downwind(draw_mask(reading, ground, near=None), ground.size)
    mass, long = mass_and_length(reading, mask, ground)["circle"]
    through = by_lines(reading, mask, ground, wind, slice(None))
    before = through[(way >= gap) & (way < at - ground.size)].mean()
    behind = through[(way >= at + gap) & (way <= 2 * at)].mean()
    return dict(
        one=rate(wind, "circle", mass, long), first=before, second=behind - before
    ), dict(mask=mask, through=through, way=way)


def two(ground, plumes, rng, ratio):
    """A reading with two leaks in the world of the station."""
    gas, first = plumes.shown["station"], CONFIG["second"]["rate"]
    a, b = rng.choice(len(gas), 2, replace=False)
    both = pair(first * gas[a], ratio * first * gas[b])
    return ground.read(both) + ground.piece(rng, both.shape)


def seconds(ground, plumes):
    """What the lines say of many pairs of plumes, as a share of the first leak."""
    rule, wind, out = CONFIG["second"], MADE["shown"]["station"]["wind"], []
    for ratio in rule["ratios"]:
        rng = np.random.default_rng(CONFIG["seed"])
        of = {"one": [], "first": [], "second": []}
        for _ in range(rule["pairs"]):
            reading = two(ground, plumes, rng, ratio)
            for n, q in apart(reading, ground, wind)[0].items():
                of[n].append(q / rule["rate"])
        q = {n: np.quantile(v, [0.1, 0.5, 0.9]).tolist() for n, v in of.items()}
        out.append(dict(ratio=ratio, of=q))
    return out


def around(ground, plumes, mask):
    """The reading and the outline around some published leaks."""
    at = np.array([[p["row"], p["column"]] for p in plumes])
    low = np.maximum(at.min(0) - CONFIG["margin"], 0)
    high = at.max(0) + CONFIG["margin"] + 1
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    return dict(
        reading=ground.reading[box].astype(int).tolist(),
        mask=mask[box].astype(int).tolist(),
        leaks=(at - low).tolist(),
    )


def shared(ground):
    """Published plumes whose outlines touch: the mass of each, and the mass of the gas
    when every pixel counts once."""
    groups = {}
    for p in json.loads((HERE / "fits/published.json").read_text()):
        own = own_outline(ground, p)
        groups.setdefault(int(own.argmax()), (own, []))[1].append(p)
    out = []
    for own, plumes in groups.values():
        if len(plumes) < 2:
            continue
        inside = [published_mask(ground, p) for p in plumes]
        once = np.any(inside, axis=0)
        out.append(
            dict(
                names=[p["name"] for p in plumes],
                apart=float(
                    np.hypot(
                        plumes[0]["row"] - plumes[1]["row"],
                        plumes[0]["column"] - plumes[1]["column"],
                    )
                    * ground.size
                ),
                published=[p["mass"] for p in plumes],
                rates=[p["rate"] for p in plumes],
                fetch=[p["fetch"] for p in plumes],
                each=[ground.mass(m) for m in inside],
                once=ground.mass(once),
                pixels=int(once.sum()),
                twice=int(np.all(inside, axis=0).sum()),
                picture=around(ground, plumes, own),
            )
        )
    return out


def blowout(ground, plumes):
    """The plume of a well out of control, that the figures show."""
    one = CONFIG["blowout"]
    gas = one["rate"] * plumes.shown["station"][one["plume"]]
    rng = np.random.default_rng(one["seed"])
    return ground.read(gas) + ground.piece(rng, gas.shape)


def shown(ground, plumes, wind):
    """The pictures of the page, and what each way makes of them."""
    rows = slice(*CONFIG["blowout"]["rows"])
    whole = lambda m: np.asarray(m)[rows].astype(int).tolist()
    reading = blowout(ground, plumes)
    cuts = [(e, *cut(reading, ground, wind, e)) for e in CONFIG["edges"]]
    strips = [(w, *broken(reading, ground, wind, w)) for w in CONFIG["blind"]["wide"]]
    rng = np.random.default_rng(CONFIG["second"]["seed"])
    both = two(ground, plumes, rng, CONFIG["second"]["shown"])
    found, parts = apart(both, ground, wind)
    return dict(
        rate=CONFIG["blowout"]["rate"],
        wind=wind,
        source=[SOURCE[0] - rows.start, SOURCE[1]],
        reading=whole(reading),
        mask=whole(draw_mask(reading, ground)),
        edges=[dict(edge=e, of=q) for e, q, _ in cuts],
        strips=[
            dict(wide=w, of=q, first=whole(m["first"]), all=whole(m["all"]))
            for w, q, m in strips
        ],
        second=dict(
            reading=whole(both),
            mask=whole(parts["mask"]),
            way=parts["way"].tolist(),
            through=parts["through"].tolist(),
            of=found,
            ratio=CONFIG["second"]["shown"],
        ),
    )


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    sizes = leaks()
    # large leaks, without the plumes that fitted the wind in 19.4
    some = np.flatnonzero((sizes > CONFIG["least"]) & ~LEARN)
    save(
        "cut",
        dict(
            count=len(some),
            rule={k: CONFIG[k] for k in ("blind", "lines", "second")},
            edges=edges(ground, plumes, sizes, some),
            strips=strips(ground, plumes, sizes, some),
            seconds=seconds(ground, plumes),
            shared=shared(ground),
            shown=shown(ground, plumes, MADE["shown"]["station"]["wind"]),
        ),
    )
