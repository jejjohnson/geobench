"""Every rule searches for the source, several times, each time from the same first runs as the others."""

import numpy as np
from ocean import HERE
from search import CONFIG, search

from geobench.tutorials.runs import run_jobs


if __name__ == "__main__":
    rules, seeds = CONFIG["rules"], range(CONFIG["repeats"])
    found = run_jobs(search, [(rule, seed) for seed in seeds for rule in rules])
    X, said = (
        np.array([one[k] for one in found]).reshape(
            len(seeds), len(rules), CONFIG["runs"], -1
        )
        for k in ("place", "said")
    )
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/race.npz", rule=list(rules), place=X.astype(np.float32), said=said
    )
    best = np.minimum.accumulate(said[..., 0], 2)
    for k, rule in enumerate(rules):
        print(
            rule,
            "median after 8, 16, … runs",
            np.median(best[:, k], 0)[7::8].round(3),
            "worst at the end",
            best[:, k, -1].max().round(3),
        )
