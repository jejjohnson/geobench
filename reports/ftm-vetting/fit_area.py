"""Tutorial 18.7, the connected-area score: the highest line above which a scene, or a
candidate, still has one connected piece of a given size. `python fit_area.py`"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from candidates import save
from hunt import RATES
from masks import Map
from scipy.ndimage import label
from trials import layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def highest_lines(map_, sizes):
    """For each size, the highest line at which one connected piece of the map has so
    many pixels, and a pixel of that piece. One pass: the pixels join from the strongest
    to the weakest, and every piece knows its size (union-find)."""
    rows, columns = map_.shape
    flat = np.pad(map_, 1, constant_values=-np.inf)
    wide = columns + 2
    values = flat.ravel()
    order = np.argsort(-values, kind="stable")[: int(np.isfinite(values).sum())]
    parent, size = np.full(values.size, -1), np.zeros(values.size, int)
    beside = [dr * wide + dc for dr, dc in STEPS]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lines, sizes, k = {}, sorted(sizes), 0
    for i in order:
        parent[i], size[i] = i, 1
        here = i
        for step in beside:
            j = i + step
            if parent[j] < 0:
                continue
            other = root(j)
            if other == here:
                continue
            if size[other] > size[here]:
                here, other = other, here
            parent[other] = here
            size[here] += size[other]
        while k < len(sizes) and size[here] >= sizes[k]:
            row, column = divmod(int(i), wide)
            lines[sizes[k]] = (float(values[i]), [row - 1, column - 1])
            k += 1
        if k == len(sizes):
            break
    return lines


def largest(map_, lines):
    """The size of the largest connected piece above each line."""
    out = []
    for line in lines:
        names, count = label(map_ > line, np.ones((3, 3)))
        out.append(int(np.bincount(names.ravel())[1:].max()) if count else 0)
    return out


def scores(map_, ok):
    """Every score of one map."""
    map_ = np.where(ok, map_, -np.inf)
    return {k: v[0] for k, v in highest_lines(map_, CONFIG["sizes"]).items()}


def one_scene(name):
    """The scores of a scene as it is and with one leak in it, many times."""
    map_ = Map(name)
    scene = map_.scene
    ok = scene.clean
    out = dict(
        name=name,
        pixel=scene.size,
        plumes=len(map_.plumes),
        empty=scores(map_.empty, ok),
        full=scores(map_.empty, scene.sees),
        turned=scores(-map_.empty, ok),
    )
    if name not in CONFIG["scenes"]:
        return out
    places = layouts(scene, "ragged", CONFIG["layouts"], seed=CONFIG["seed"])
    picks = [(one, n) for one in places for n in range(1, one.count + 1)]
    rng = np.random.default_rng(CONFIG["seed"])
    picks = [picks[i] for i in rng.choice(len(picks), CONFIG["leaks"], replace=False)]
    out["leaks"] = []
    for k in CONFIG["rates"]:
        rows = []
        for one, n in picks:
            gas = np.where(one.names == n, one.gas, 0) * RATES[k]
            rows.append(scores(map_.read(gas), ok))
        out["leaks"].append(rows)
    return out


def chance(with_, without):
    """The chance that a scene with a leak scores above another one without."""
    good, bad = np.asarray(with_), np.asarray(without)
    pairs = [
        (good[i] > bad[j]) + 0.5 * (good[i] == bad[j])
        for i in range(len(good))
        for j in range(len(bad))
        if i != j
    ]
    return float(np.mean(pairs))


if __name__ == "__main__":
    names = [*CONFIG["scenes"], *CONFIG["more"]]
    with ProcessPoolExecutor(CONFIG["at_once"], get_context("spawn")) as pool:
        rows = list(pool.map(one_scene, names))
    clean = [r for r in rows if "leaks" in r]
    ranking = {
        size: [
            chance(
                [[leak[size] for leak in r["leaks"][j]] for r in clean],
                [r["empty"][size] for r in clean],
            )
            for j in range(len(CONFIG["rates"]))
        ]
        for size in CONFIG["sizes"]
    }
    # The same score for one plume and for one false find
    map_ = Map(CONFIG["slide"]["scene"])
    lines = np.round(np.arange(*CONFIG["slide"]["lines"]), 3)
    slides = {}
    for words, (row, column) in CONFIG["slide"]["places"].items():
        half = CONFIG["slide"]["half"]
        r, c = (
            int(np.clip(m - half, 0, n - 2 * half))
            for m, n in zip((row, column), map_.empty.shape, strict=True)
        )
        piece = map_.empty[r : r + 2 * half, c : c + 2 * half]
        slides[words] = dict(
            map=piece.round(2).tolist(),
            largest=largest(piece, lines),
            scores={k: v[0] for k, v in highest_lines(piece, CONFIG["sizes"]).items()},
        )
    save(
        "area",
        dict(
            sizes=CONFIG["sizes"],
            rates=[float(RATES[k]) for k in CONFIG["rates"]],
            scenes=rows,
            ranking=ranking,
            lines=lines.tolist(),
            slides=slides,
        ),
    )
    print(ranking)
    for r in rows:
        print(r["name"], r["plumes"], {k: round(v, 2) for k, v in r["full"].items()})
