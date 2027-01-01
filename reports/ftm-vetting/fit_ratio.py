"""Tutorial 18.3, the absorption-shape test, from the candidates of `fit_zoo.py`: some
of them in full, what pairing is good for, and the misfit by kind, degree and gas."""

import json

import numpy as np
from candidates import HERE, TEST, Wide, around, jax, null_masks, save
from radtrax.retrieval.absorption import d_norm, fit_transmittance

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ZOO = read_settings(HERE / "fit_zoo.py")
SCENES = CONFIG["scenes"]


def zoo(name):
    """The candidates of a scene, and the arrays that go with them."""
    rows = json.loads((HERE / f"fits/zoo_{name}.json").read_text())
    with np.load(HERE / f"fits/zoo_{name}.npz") as f:
        return rows, dict(f)


def in_full(ratio, arrays):
    """One ratio spectrum with its curve and its plume for each degree, and how the
    misfit goes up and down with the gas."""
    out = {}
    for degree in CONFIG["degrees"]:
        fit = fit_transmittance(
            ratio, arrays["table"], arrays["grid"], arrays["nm"], degree=degree
        )
        # The misfit for each amount of gas, over the one without any
        left = [
            float(
                fit_transmittance(
                    ratio,
                    arrays["table"][[i]],
                    arrays["grid"][[i]],
                    arrays["nm"],
                    degree=degree,
                ).residual_ss
            )
            for i in range(0, len(arrays["grid"]), CONFIG["every"])
        ]
        out[degree] = dict(
            curve=np.asarray(fit.continuum).tolist(),
            gas=np.asarray(fit.transmittance).tolist(),
            delta=float(fit.delta),
            misfit=float(d_norm(ratio, fit)),
            left=(np.array(left) / left[0]).tolist(),
        )
    return dict(ratio=ratio.tolist(), degrees=out)


def pairing(seen, masks, taken, rng):
    """How much a ratio scatters over places without gas, with pairs that look alike and
    with pairs by lot: the spread from channel to channel after the smooth curve."""
    w, out = seen.wide, dict(alike=[], lot=[], alike_raw=[], lot_raw=[])
    for mask in masks:
        for copy in seen_copies(seen, mask, taken, CONFIG["each"], rng):
            seeds = seen.seeds(copy)
            pool = seen.pool(seeds, taken)
            if pool.sum() < 2 * seeds.sum():
                continue
            count = max(round(TEST["keep"] * seeds.sum()), 1)
            box = around(seeds | pool, 0)
            light = w.light[box][..., w.fit]
            one, two = (np.argwhere(x[box]) for x in (seeds, pool))
            one, two = (x[rng.choice(len(x), count, replace=False)] for x in (one, two))
            lot = light[tuple(one.T)].sum(0) / light[tuple(two.T)].sum(0)
            for name, ratio in (("alike", seen.test(seeds, pool).ratio), ("lot", lot)):
                flat = fit_transmittance(
                    ratio, w.table[:1], w.grid[:1], w.scene.nm, degree=TEST["degree"]
                )
                out[name].append(float(np.std(ratio / np.asarray(flat.continuum))))
                out[f"{name}_raw"].append(float(np.std(ratio / ratio.mean())))
    return {k: np.quantile(v, [0.25, 0.5, 0.75]).tolist() for k, v in out.items()}


def seen_copies(seen, mask, taken, count, rng):
    """Copies of an outline where no candidate is."""
    key = jax.random.key(int(rng.integers(2**31)))
    return null_masks(mask, count, key=key, exclude=taken[None])


if __name__ == "__main__":
    all_ = {name: zoo(name) for name in SCENES}
    shown = {}
    for words, pick in CONFIG["shown"].items():
        rows, arrays = all_[pick["scene"]]
        some = [
            (np.hypot(*np.subtract(r["at"], pick["at"])), i)
            for i, r in enumerate(rows["candidates"])
            if r["rate"] == 0 and r["pixels"] >= pick.get("pixels", 0)
        ]
        i = min(some)[1]
        r = rows["candidates"][i]
        shown[words] = in_full(arrays["ratio"][i], arrays) | dict(
            at=r["at"],
            pixels=r["pixels"],
            kind=r["kind"],
            name=r["name"],
            pairs=r["pairs"],
            gain=r["gain"],
            nm=arrays["nm"].tolist(),
        )
    pairs = {}
    rng = np.random.default_rng(CONFIG["seed"])
    for name in SCENES:
        seen = Wide(name).seen()
        found = seen.found(seen.line())
        masks = [m for m in found if m.sum() >= CONFIG["least"]][: CONFIG["masks"]]
        pairs[name] = pairing(seen, masks, seen.taken(found), rng)
    save(
        "ratio",
        dict(
            grid=all_[SCENES[0]][1]["grid"][:: CONFIG["every"]].tolist(),
            shown=shown,
            pairs=pairs,
            rates=all_[SCENES[0]][0]["rates"],
            zoo={
                name: [
                    {
                        k: r[k]
                        for k in (
                            "kind",
                            "rate",
                            "name",
                            "gas",
                            "found",
                            "pixels",
                            "misfit",
                            "gain",
                        )
                    }
                    for r in rows["candidates"]
                ]
                for name, (rows, _) in all_.items()
            },
        ),
    )
