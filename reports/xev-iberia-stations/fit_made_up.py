"""The test of tutorial 12.2 on made-up networks, whose 100-year levels we know."""

import json

import numpy as np
from group import MODELS, Sampler
from network import HERE, alone, level, made_up, stations, told

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    _, _, y = stations()
    fit = json.loads((HERE / "fits/pooling.json").read_text())["groups"]["pooled"]
    centre, spread = (np.array(fit[k])[:, 0] for k in ("centre", "spread"))
    rng = np.random.default_rng(CONFIG["seed"])
    sampler = Sampler(len(y), CONFIG["warm"], CONFIG["draws"])
    out = {}
    for kind, like in (("short", np.zeros((len(y), CONFIG["short"]))), ("real", y)):
        kept = {}
        for i in range(CONFIG["networks"]):
            v = centre + spread * rng.standard_normal((len(y), 3))
            truth, made = level(v), made_up(v, like, rng)
            fits = dict(alone=alone(made, i)) | {
                k: sampler(made, k, i).v for k in MODELS
            }
            for k, d in fits.items():
                middle, low, high = told(level(d)).T
                kept.setdefault(k, []).append(
                    (
                        np.log(middle / truth),
                        (low <= truth) & (truth <= high),
                        high / low,
                    )
                )
        out[kind] = {}
        for k, parts in kept.items():
            off, held, wide = (np.array(q) for q in zip(*parts, strict=True))
            out[kind][k] = dict(
                error=float(np.exp(rms(off)) - 1),
                errors=[float(np.exp(rms(q)) - 1) for q in off],
                held=float(held.mean()),
                wide=float(np.median(wide)),
            )
            print(
                kind,
                k,
                {a: np.round(b, 3) for a, b in out[kind][k].items()},
                flush=True,
            )
    (HERE / "fits/made_up.json").write_text(json.dumps(out))
