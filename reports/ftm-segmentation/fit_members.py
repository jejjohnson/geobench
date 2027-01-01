"""Train one more network as chapter 16 trained `desert`: `python fit_members.py <seed>`."""

import sys
import time

import equinox as eqx
import numpy as np
from worlds import HERE  # first: it sets the path to chapter 16
from grounds import SCENES, Ground
from net import CONFIG as NET
from net import Detector, implanted, tiles, train


if __name__ == "__main__":
    seed, start = int(sys.argv[1]), time.time()
    rng = np.random.default_rng(seed)
    names = [n for n, s in SCENES.items() if s["kind"] == "desert"]
    made = [
        implanted(g, rng)
        for g in map(Ground, names)
        for _ in range(NET["leaks"]["copies"] * 8 // len(names))
    ]
    detector, path = train(Detector.begin(seed), lambda rng: tiles(rng, made), seed)
    (HERE / "nets").mkdir(exist_ok=True)
    eqx.tree_serialise_leaves(HERE / f"nets/member_{seed}.eqx", detector)
    print(seed, f"{time.time() - start:.0f} s, loss {path[-100:].mean():.3f}")
