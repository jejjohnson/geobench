"""Every instrument hidden once: how warm is the core of the warm layer at its visits, and how deep?

The core is the warmest of the 65 depths. The places and the settings are those of all visits; the mean and the spread
of the profiles are taken again without the hidden instrument.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
from geobench.kb.backends.numpy.prediction import quantile_crps
from model import (
    HERE,
    Places,
    Samples,
    Visits,
    Waves,
    Weights,
    choose,
    gram,
    inputs,
    ripples,
    settings,
    whitened,
)
from scipy.linalg import cholesky, solve_triangular
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


M, F, S, SEED = CONFIG["m"], CONFIG["f"], CONFIG["s"], CONFIG["seed"]
FAR = CONFIG["far"]  # km to the nearest visit of another instrument


def cores(celsius, z):
    """The temperature of the warmest depth and that depth, over the last axis."""
    return celsius.max(axis=-1), z[celsius.argmax(axis=-1)]


def main():
    visits, theta, rng = Visits(), settings(), np.random.default_rng(SEED)
    z, V, L = visits.z, len(visits.g), len(visits.z)
    x = inputs(visits.place, z)
    places, waves = (
        Places(theta, choose(theta, inputs(visits.place, z[::3]), M)),
        Waves(theta, M, SEED),
    )
    root = cholesky(ripples(theta, z), lower=True)
    parts = {
        name: whitened(theta, way.features, visits.place, z)
        for name, way in (("places", places), ("waves", waves))
    }
    # the prior's part of every draw, once: at the visits and at the places
    prior = Samples(theta, F, S, rng)
    blocks = [slice(i, i + 5000) for i in range(0, len(x), 5000)]
    with ThreadPoolExecutor(4) as pool:
        there = np.concatenate(
            list(pool.map(lambda b: prior.waves(x[b]), blocks)), axis=1
        ).reshape(S, V, L)
    at_places = prior.waves(places.Z).T + np.sqrt(1e-6) * theta["size"] * rng.normal(
        size=(M, S)
    )
    own = (rng.normal(size=(S, V, L)) @ root.T).astype("f4")  # ripples of each visit
    names = np.unique(visits.instrument)
    each = {
        name: {i: gram(U[visits.instrument == i].reshape(-1, M)) for i in names}
        for name, U in parts.items()
    }
    total = {name: sum(one.values()) for name, one in each.items()}
    out = {}
    for i in names:
        hidden = visits.instrument == i
        seen = np.flatnonzero(~hidden)
        w = 1 / np.bincount(visits.instrument[seen])[visits.instrument[seen]]
        w /= w.sum()
        m = w @ visits.celsius[seen]
        s = np.sqrt(w @ (visits.celsius[seen] - m) ** 2)
        white = solve_triangular(
            root, ((visits.celsius[seen] - m) / s).T, lower=True
        ).T.ravel()
        truth = cores(visits.celsius[hidden], z)
        here = x.reshape(V, L, 4)[hidden].reshape(-1, 4)
        shape = (S, hidden.sum(), L)
        found = {}
        for name, U in parts.items():
            solved = Weights(
                total[name] - each[name][i], U[seen].reshape(-1, M).T @ white
            )
            features = (places if name == "places" else waves).features(here)
            found["map, " + name] = m + s * (features @ solved.mean).reshape(shape[1:])
            weights = solved.draw(rng, S)
            draws = (features @ weights).T.reshape(shape)
            if name == "places":
                # v = K_ZZ⁻¹ (u − f₀(Z)), and k(x, Z) v = U Lᵀ v
                found["places only"] = m + s * (draws + own[:, hidden])
                draws = there[:, hidden] + (
                    features
                    @ (weights - solve_triangular(places.L, at_places, lower=True))
                ).T.reshape(shape)
            found[name + ", smooth"] = m + s * draws
            found[name] = m + s * (draws + own[:, hidden])
        near = np.argmin(
            (
                (visits.place[hidden][:, None, :2] - visits.place[seen][None, :, :2])
                ** 2
            ).sum(axis=2),
            axis=1,
        )
        found["nearest visit"] = visits.celsius[seen][near]
        found["mean profile"] = np.broadcast_to(m, shape[1:])
        out[int(i)] = dict(
            truth=truth,
            far=np.sqrt(
                (
                    (visits.place[hidden][:, :2] - visits.place[seen][near][:, :2]) ** 2
                ).sum(axis=1)
            ),
        )
        for name, celsius in found.items():
            out[int(i)][name] = cores(celsius, z)
        print(i, hidden.sum(), flush=True)
    return visits, out


def table(out, near=0, far=np.inf):
    """How far each way is from the hidden cores, and what its samples say, for visits with another one at near to far km."""
    use = {i: (one["far"] >= near) & (one["far"] < far) for i, one in out.items()}
    rows = {"visits": int(sum(one.sum() for one in use.values()))}
    for name in next(iter(out.values())):
        if name in ("truth", "far"):
            continue
        rows[name] = {}
        for which, what in enumerate(("celsius", "metres")):
            truth = np.concatenate(
                [one["truth"][which][use[i]] for i, one in out.items()]
            )
            guess = np.concatenate(
                [one[name][which][..., use[i]] for i, one in out.items()], axis=-1
            )
            point = guess if guess.ndim == 1 else np.median(guess, axis=0)
            row = dict(
                miss=float(np.abs(point - truth).mean()),
                rms=float(np.sqrt(((point - truth) ** 2).mean())),
                bias=float((point - truth).mean()),
            )
            if guess.ndim == 2:
                low, high = np.quantile(guess, [0.05, 0.95], axis=0)
                row |= dict(
                    crps=float(quantile_crps(np.sort(guess, axis=0).T, truth).mean()),
                    inside=float(((truth >= low) & (truth <= high)).mean()),
                    wide=float((high - low).mean()),
                    mean_bias=float((guess.mean(axis=0) - truth).mean()),
                )
            rows[name][what] = row
    return rows


if __name__ == "__main__":
    visits, out = main()
    rows = {"all": table(out)} | {
        f"{a} to {b} km": table(out, a, b) for a, b in pairwise(FAR)
    }
    (HERE / "fits/hidden.json").write_text(json.dumps(rows, indent=1))
    order = np.concatenate([np.flatnonzero(visits.instrument == i) for i in out])
    keep = {"visit": order, "far": np.concatenate([one["far"] for one in out.values()])}
    for which, what in enumerate(("celsius", "metres")):
        keep["truth_" + what] = np.concatenate(
            [one["truth"][which] for one in out.values()]
        )
        for name in ("map, places", "places", "waves", "nearest visit"):
            guess = np.concatenate([one[name][which] for one in out.values()], axis=-1)
            keep[f"{name}_{what}"] = (
                guess
                if guess.ndim == 1
                else np.quantile(guess, [0.05, 0.5, 0.95], axis=0)
            )
    np.savez_compressed(HERE / "fits/hidden.npz", **keep)
    print(json.dumps(rows["all"], indent=1))
