"""Tutorial 18.2, from a candidate to seeds and a pool: numbers of one published plume,
of copies of its outline without gas, and of leaks whose gas we know."""

import jax
import numpy as np
from candidates import HUNT, TEST, Wide, is_ours, misfit, save
from hunt import RATES
from plumax.vetting import null_masks
from radtrax import DegenerateInputError
from scipy.ndimage import binary_dilation
from trials import layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def tried(seen, mask, taken, how):
    """Gas and misfit for one choice of seeds and pool, or None if it can't be had."""
    try:
        t = seen.quick(mask, taken, **how)
    except DegenerateInputError:
        return None
    return float(t.delta), misfit(t), int(t.n_pairs)


def choices():
    """Each choice of the page, one thing changed at a time."""
    for k in CONFIG["seeds"]:
        for grow in CONFIG["grow"]:
            yield f"seeds {k} {grow}", dict(k=k, grow=grow)
    for calm in CONFIG["calm"]:
        yield f"calm {calm}", dict(calm=calm)
    for box in CONFIG["boxes"]:
        yield f"box {box}", dict(box=box)


def view(seen, mask, taken, middle):
    """The piece of the map around a plume, with the seeds and the pool of every choice."""
    high, wide = CONFIG["piece"]
    r, c = int(middle[0] - high // 2), int(middle[1] - wide // 2)
    box = slice(r, r + high), slice(c, c + wide)
    seeds = {
        f"{k} {g}": seen.seeds(mask, k, g)
        for k in CONFIG["seeds"]
        for g in CONFIG["grow"]
    }
    pools = {name: seen.pool(chosen, taken) for name, chosen in seeds.items()}
    return dict(
        map=seen.reading[box].round(1).tolist(),
        light=seen.wide.scene.ln[box].mean(-1).round(3).tolist(),
        outline=mask[box].astype(int).tolist(),
        taken=(taken & ~mask)[box].astype(int).tolist(),
        seeds={name: s[box].astype(int).tolist() for name, s in seeds.items()},
        pools={name: p[box].astype(int).tolist() for name, p in pools.items()},
        counts={name: int(p.sum()) for name, p in pools.items()},
    )


if __name__ == "__main__":
    wide = Wide("desert")
    seen = wide.seen()
    line = seen.line()
    found = seen.found(line)
    taken = seen.taken(found)
    plume = next(p for p in wide.plumes if p["name"] == CONFIG["shown"])
    far = [
        np.hypot(*(np.argwhere(m) - [plume["row"], plume["column"]]).T).min()
        for m in found
    ]
    mask = found[int(np.argmin(far))]
    ways = dict(choices())
    one = {n: tried(seen, mask, taken, how) for n, how in ways.items()}

    # Copies of the outline where no gas is: what is left is the choice's own doing
    key = jax.random.key(CONFIG["seed"])
    copies = null_masks(mask, CONFIG["copies"], key=key, exclude=taken[None])
    empty = {
        n: [t[0] for c in copies if (t := tried(seen, c, taken, how))]
        for n, how in ways.items()
        if n.startswith("seeds")
    }
    strongest = {
        f"seeds {k} {g}": [
            float(seen.reading[seen.seeds(c, k, g)].mean()) for c in copies
        ]
        for k in CONFIG["seeds"]
        for g in CONFIG["grow"]
    }

    # Leaks of ours: what comes back of gas that we know
    leaks = layouts(wide.scene, "ragged", CONFIG["layout"])[-1]
    gas = RATES[CONFIG["leak"]] * leaks.gas
    with_ = wide.seen(gas)
    masks = with_.found(line)
    others = with_.taken(masks)
    known, old = [], np.any(found, axis=0)
    for m in masks:
        if not is_ours(m, leaks.names, old):
            continue
        row = {n: tried(with_, m, others, how) for n, how in ways.items()}
        # The pool as somebody would draw it who forgets the other candidates
        row["careless"] = tried(with_, m, m, dict(calm=CONFIG["calm"][-1]))
        row["truth"] = {
            f"{k} {g}": float(gas[with_.seeds(m, k, g)].mean())
            for k in CONFIG["seeds"]
            for g in CONFIG["grow"]
        }
        rim = binary_dilation(m, iterations=CONFIG["rim"]) & ~m
        row["rim"] = float(gas[rim].mean())
        row["pixels"] = int(m.sum())
        known.append(row)
    save(
        "seeds",
        dict(
            plume=CONFIG["shown"],
            pixels=int(mask.sum()),
            line=line,
            noise=seen.noise,
            touch=HUNT["touch"],
            test=TEST,
            view=view(seen, mask, taken, np.argwhere(mask).mean(0)),
            one=one,
            empty=empty,
            strongest=strongest,
            leak=float(RATES[CONFIG["leak"]]),
            known=known,
        ),
    )
    print(one, len(known))
