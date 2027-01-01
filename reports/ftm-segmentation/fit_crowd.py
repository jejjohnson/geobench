"""Train the network of 17.10: `python fit_crowd.py <seed>`."""

import sys
import time

import numpy as np
from crowd import CONFIG, Crowd, crowded, store, train
from grounds import SCENES, Ground


if __name__ == "__main__":
    seed, start = int(sys.argv[1]), time.time()
    rng = np.random.default_rng(seed)
    names = [n for n, s in SCENES.items() if s["kind"] == CONFIG["kinds"]]
    made = [crowded(g, rng) for g in map(Ground, names) for _ in range(CONFIG["copies"])]
    net, path = train(Crowd.begin(seed), made, seed)
    store(f"crowd_{seed}", net)
    print(seed, f"{time.time() - start:.0f} s, loss {path[:50].mean():.2f} to {path[-100:].mean():.3f}")
