"""The numbers of the page on valid kernels."""

import json

import numpy as np
from globe import (
    HERE,
    LEARN,
    RADIUS,
    TEST,
    WAYS,
    area,
    arc,
    chord,
    december,
    draw_places,
    of_distance,
    on_globe,
    spectrum,
)
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CASES = [
    ("arc", "rbf"),
    ("chord", "rbf"),
    ("arc", "matern32"),
    ("chord", "matern32"),
    ("arc", "matern12"),
]
LENGTHS = list(CONFIG["lengths"])  # 1,000 km
NOISE = list(CONFIG["noise"])  # variance, for a kernel of size one


def rule(places, all_):
    """Rules of thumb for how alike two places are. Smallest eigenvalue of their matrix, for 300 places."""
    d, x = arc(places, places), on_globe(places) / RADIUS
    cut = np.clip(1 - chord(places, places) / 3, 0, None) ** 4 * (
        1 + 4 * chord(places, places) / 3
    )
    rules = {
        "near": (d <= 1).astype(float),
        "near_smooth": cut,
        "triangle": np.clip(1 - d / 3, 0, None),
        "cosine": np.cos(2 * np.pi * d / 10),
        "tanh": np.tanh(2 * x @ x.T - 1),
        "rbf_arc": of_distance("rbf", d, 8),
        "rbf_chord": of_distance("rbf", chord(places, places), 8),
        "matern12_arc": of_distance("matern12", d, 8),
    }
    return {k: float(np.linalg.eigvalsh(K)[0]) for k, K in rules.items()}


def maps():
    """Fill the map of each December from 300 places. The noise is chosen on the first ten years, the errors are of the next ten."""
    wrong, below = {}, {}
    small = {}
    for year in (*LEARN, *TEST):
        places, warmer = december(year)
        seen = draw_places(places, year)
        rest = np.setdiff1d(np.arange(len(places)), seen)[::3]
        w, y = area(places[rest]), warmer[seen]
        ways = {
            k: (f(places[seen], places[seen]), f(places[rest], places[seen]))
            for k, f in WAYS.items()
        }
        for way, name in CASES:
            for ell in LENGTHS:
                K, across = (of_distance(name, d, ell) for d in ways[way])
                values, V = np.linalg.eigh(K)
                small.setdefault((way, name, ell), []).append(values[0])
                left, right = across @ V, V.T @ (y - y.mean())
                for noise in NOISE:
                    guess = y.mean() + (left / (values + noise)) @ right
                    spread = 1 - (left**2 / (values + noise)).sum(1)
                    wrong[way, name, ell, noise, year] = np.sqrt(
                        (w * (guess - warmer[rest]) ** 2).sum()
                    )
                    below[way, name, ell, noise, year] = (w * (spread < 0)).sum()
    out = []
    for way, name in CASES:
        for ell in LENGTHS:
            mean = lambda of, noise, years: float(
                np.mean([of[way, name, ell, noise, y] for y in years])
            )
            best = min(NOISE, key=lambda n: mean(wrong, n, LEARN))
            out.append(
                dict(
                    way=way,
                    kernel=name,
                    ell=ell,
                    noise=best,
                    error=mean(wrong, best, TEST),
                    worst=max(wrong[way, name, ell, best, y] for y in TEST),
                    below=mean(below, best, TEST),
                    below_little=mean(below, 1e-4, TEST),
                    smallest=float(np.min(small[way, name, ell])),
                    errors={n: mean(wrong, n, TEST) for n in NOISE},
                )
            )
    return out


def plain():
    """The mean of the 300 places, and the nearest place."""
    mean, near = [], []
    for year in TEST:
        places, warmer = december(year)
        seen = draw_places(places, year)
        rest = np.setdiff1d(np.arange(len(places)), seen)[::3]
        w = area(places[rest])
        off = lambda guess: np.sqrt((w * (guess - warmer[rest]) ** 2).sum())
        mean.append(off(warmer[seen].mean()))
        near.append(off(warmer[seen][arc(places[rest], places[seen]).argmin(1)]))
    return dict(mean=float(np.mean(mean)), nearest=float(np.mean(near)))


if __name__ == "__main__":
    places, warmer = december(2015)
    seen = draw_places(places, 2015)
    weights = {
        f"{n}_{ell}": spectrum(lambda d: of_distance(n, d, ell)).tolist()
        for n in ("rbf", "matern32", "matern12")
        for ell in LENGTHS
    }
    said = dict(
        cells=len(places),
        plain=plain(),
        maps=maps(),
        rules=rule(places[seen], places),
        weights=weights,
        middle=float(
            np.median(arc(places[seen], places[seen])[np.triu_indices(len(seen), 1)])
        ),
    )
    (HERE / "fits/valid.json").write_text(json.dumps(said, indent=1) + "\n")
    print(said["cells"], said["plain"], said["middle"])
    for m in said["maps"]:
        print(
            m["way"],
            m["kernel"],
            m["ell"],
            m["noise"],
            round(m["error"], 3),
            round(m["worst"], 2),
            round(m["below"], 3),
            round(m["below_little"], 3),
            f"{m['smallest']:.1e}",
        )
    print({k: f"{v:.1e}" for k, v in said["rules"].items()})
    print({k: (f"{min(v):.1e}", int(np.argmin(v))) for k, v in weights.items()})
