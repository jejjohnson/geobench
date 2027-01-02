"""A world that we know: the same year with other maps of coal, oil and gas, rice and
wetlands, other first air, a satellite with an offset, and noise."""

import numpy as np
from run_responses import CONFIG as RUNS
from world import HERE, REGIONS, field, month_sum, regions, unknowns

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def added():
    """What that world lets out on top of our maps   [Tg in each month], by kind."""
    out = {"rest": 0, "wetlands": 0}
    for name, (more, less) in RUNS["rivals"].items():
        kind = "wetlands" if name == "wetlands" else "rest"
        out[kind] = out[kind] + sum(map(field, more)) - sum(map(field, less))
    return {k: month_sum(v) for k, v in out.items()}


def by_region(maps):
    """Sums over the regions   (region, month)."""
    return np.stack([maps[:, regions() == i].sum(1) for i in range(len(REGIONS))])


def known_world(runs, p, seed=None, noise=True):
    """What that world would measure with the same instruments, and its departures from
    our maps for `unknowns()`   (unknown, month)."""
    rng = np.random.default_rng(CONFIG["seed"] if seed is None else seed)
    which = [n for n, name in enumerate(runs["names"]) if name.startswith("rival")]
    sat = np.isin(runs["keys"] % 3312 // 72, np.unique(p.site[p.sat].astype(int) // 72))
    flasks = np.isin(np.load(HERE / "fits/eyes.npz")["flask_site"], p.site[~p.sat])
    clean = np.concatenate(
        [
            runs["others_low"][which].sum(0)[sat],
            runs["others_flasks"][which].sum(0)[flasks],
        ]
    )
    size = len(unknowns()) * 12
    some = rng.standard_normal(p.h.shape[1] - size) * np.sqrt(np.diag(p.b)[size:])
    y = clean + p.h[:, size:] @ some
    if noise:
        y = y + rng.standard_normal(len(y)) * np.sqrt(p.r)
    more = {k: by_region(v) for k, v in added().items()}
    return dict(y=y, q=np.stack([more[k][i] for k, i in unknowns()]), some=some)
