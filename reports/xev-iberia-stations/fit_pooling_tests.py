"""The tests of tutorial 12.2 on real years that the fits don't see, for the stations alone, in one group and in two."""

import json

import numpy as np
from group import MODELS, Sampler, in_two
from network import HERE, alone, coastal, level, score, stations, told

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    where, years, y = stations()
    near, there = coastal(where), np.isfinite(y)
    asked = dict(warm=CONFIG["warm"], draws=CONFIG["draws"])
    every, coast, rest = (
        Sampler(k, **asked) for k in (len(y), near.sum(), (~near).sum())
    )
    out = dict(rare=CONFIG["rare"], coastal=int(near.sum()), rows=[])
    for n in CONFIG["seen"]:
        kept = {}
        for split in range(CONFIG["splits"]):
            seed = CONFIG["seed"] + split
            rng = np.random.default_rng(seed)
            # one random order of the years for all stations, so that they are young together: each one sees the first n that it has
            order = np.where(there, rng.random(y.shape[1]), 2.0)
            rank = np.argsort(np.argsort(order, 1), 1)
            seen, hidden = np.where(rank < n, y, np.nan), there & (rank >= n)
            fits = dict(alone=alone(seen, seed))
            fits |= {k: every(seen, k, seed).v for k in MODELS}
            fits["two"] = in_two((coast, rest), seen, near, seed)[0]
            for k, v in fits.items():
                log_p, chance = score(v, np.where(hidden, y, 1.0))
                kept.setdefault(k, []).append((log_p, chance, hidden, told(level(v))))
        base = [q[0] for q in kept["alone"]]
        for k, parts in kept.items():
            row = dict(seen=n, model=k)
            for name, part in (("all", near | ~near), ("coast", near), ("rest", ~near)):
                gain = [
                    (p[0] - b)[part][p[2][part]].sum()
                    for p, b in zip(parts, base, strict=True)
                ]
                chance = np.concatenate([p[1][part][p[2][part]] for p in parts])
                row[name] = dict(
                    hidden=int(parts[0][2][part].sum()),
                    gain=[float(g) for g in gain],
                    passed=[float((chance < r).mean()) for r in CONFIG["rare"]],
                )
            row["wide"] = float(np.median([p[3][:, 2] / p[3][:, 1] for p in parts]))
            out["rows"].append(row)
            print(
                n,
                k,
                {
                    a: (
                        np.round(row[a]["gain"], 0).tolist(),
                        np.round(100 * np.array(row[a]["passed"]), 2).tolist(),
                    )
                    for a in ("all", "coast", "rest")
                },
                round(row["wide"], 2),
                flush=True,
            )
    (HERE / "fits/pooling_tests.json").write_text(json.dumps(out))
