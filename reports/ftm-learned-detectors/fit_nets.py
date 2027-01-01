"""Train one of the networks of chapter 16: `python fit_nets.py <name>`."""

import json
import sys
import time

import numpy as np
from grounds import HERE, SCENES, Ground, look
from net import CONFIG as NET
from net import Detector, implanted, store, tiles, train

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def published():
    """The scenes with published plumes: what the network sees, and the masks."""
    for name, about in SCENES.items():
        if about["kind"] == "plumes":
            ground = Ground(name)
            yield look(ground.ln, ground)[0], ground.mask & ground.sees


if __name__ == "__main__":
    name = sys.argv[1]
    c = CONFIG["usual"] | CONFIG["nets"][name]
    start, rng = time.time(), np.random.default_rng(c["seed"])
    names = [
        n
        for kind in c["kinds"]
        for n in [n for n, s in SCENES.items() if s["kind"] == kind][: c["most"]]
    ]
    # as many copies in all, however many scenes there are
    copies = NET["leaks"]["copies"] * 8 // len(names) if c["real"] < 1 else 0
    made = [
        implanted(g, rng, c["shape"], c["seen"], c["forget"], c["noise_only"])
        for g in map(Ground, names if copies else [])
        for _ in range(copies)
    ]
    real = list(published()) if c["real"] else []
    detector, path = train(
        Detector.begin(c["seed"], c["uses"]),
        lambda rng: tiles(rng, made, real, c["real"]),
        c["seed"],
    )
    store(name, detector)
    blocks = np.array_split(path, 60)
    file = HERE / f"nets/{name}.json"
    file.write_text(json.dumps(dict(loss=[float(b.mean()) for b in blocks]), indent=1))
    print(name, f"{time.time() - start:.0f} s, loss {path[-100:].mean():.3f}")
