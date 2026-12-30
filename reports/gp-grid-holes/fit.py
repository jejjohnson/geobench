"""The four settings with the highest score on all readings, the map, and what the full problem takes.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:fit

Writes `fits/settings.json`, and `fits/map.npz` with the best guess and the error bar of every cell (64 draws).
"""

import numpy as np
from model import GUESS, HERE, Sheet, bay, centred, distances, fit, save


if __name__ == "__main__":
    table, km, _ = bay()
    table, level = centred(table)
    apart = distances(km)
    settings, about = fit(table, apart, GUESS, say=True)
    grid = Sheet(table, apart, settings).prepare()
    save(
        "settings.json",
        {
            "readings": len(grid.y),
            "holes": int((~grid.seen).sum()),
            "settings": settings,
            **about,
        },
    )
    guess = grid.everywhere(grid.weights())[:, :, 0]
    bar = grid.draws(64).std(axis=2, ddof=1)
    np.savez_compressed(
        HERE / "fits" / "map.npz",
        guess=guess.astype(np.float32),
        bar=bar.astype(np.float32),
        level=level.astype(np.float32),
    )
