"""Tutorial 13.3: a background from the neighbourhood, from a detector column, or from
both with clusters, over fields in Flevoland."""

import numpy as np
from grounds import kinds_of
from hunt import RATES, Judge, one_ground, piece, save, weigh
from nearby import Fields, around, judged

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    fields = Fields()
    s, flat, ways = fields.scene, fields.flat, fields.ways
    chance = {one.pop("name"): one for one in run_jobs(judged, [(n,) for n in ways])}

    # what a window takes from a plume: the mean gas of the neighbours
    one = Judge(s).leaks[0]
    gas = one.gas[..., None]
    own = one.names > 0
    kept = {
        str(w): {
            str(g): float((gas - around(gas, w, g))[own].sum() / gas[own].sum())
            for g in (0, CONFIG["guard"])
            if g < w
        }
        for w in CONFIG["windows"]
    }
    show = CONFIG["show"]
    maps = {name: ways[name](s.ln) for name in list(ways)[:6]}
    maps["window"] = ways[f"window {CONFIG['window']}"](s.ln)
    levels = np.nanmean(s.ln, 0) - s.ln.mean((0, 1))
    weights, _ = weigh(np.cov(flat[s.clean].T), s.faint)
    save(
        "local_windows",
        dict(
            clean=int(s.clean.sum()),
            square=s.square,
            pixel=s.size,
            bands=s.bands,
            rates=RATES.tolist(),
            chance=chance,
            kept=kept,
            spread={name: float(m.std()) for name, m in maps.items()},
            expected=dict(
                one=one_ground(s.ln, s.clean, s.faint)[1],
                zeros=one_ground(flat, s.clean, s.faint)[1],
            ),
            stripes=float((levels @ weights).std()),
            shares=(
                np.bincount(kinds_of(fields.fit, flat).ravel()) / s.clean.size
            ).tolist(),
            show=show,
            photo=piece(s.light.mean(-1), show).tolist(),
            maps={name: piece(m, show).tolist() for name, m in maps.items()},
        ),
    )
