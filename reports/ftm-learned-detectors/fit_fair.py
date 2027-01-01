"""Tutorial 16.4: who finds which leak. Everything comes from the saved trials."""

import json

import numpy as np
from grounds import HERE
from trials import half

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def hits(way, false):
    return np.array([[int(h) for h in row] for row in way["falses"][false]["hits"]])


if __name__ == "__main__":
    c, out, rng = CONFIG, {}, np.random.default_rng(CONFIG["seed"])
    for name, (rival, net) in c["pairs"].items():
        t = json.loads((HERE / f"fits/trials_{name}.json").read_text())
        rates, one = np.array(t["rates"]), {}
        for false in c["falses"]:
            a, b = hits(t["ways"][rival], false), hits(t["ways"][net], false)
            # the same leaks for both: redraw the leaks, not the two methods apart
            ratio = []
            for _ in range(c["tries"]):
                who = rng.integers(0, len(a), len(a))
                x, y = (half(v[who], rates, tries=0)["half"] for v in (a, b))
                if x and y:
                    ratio.append(y / x)
            one[false] = dict(
                both=(a & b).sum(0).tolist(),
                rival=(a & ~b & 1).sum(0).tolist(),
                net=(b & ~a & 1).sum(0).tolist(),
                neither=((1 - a) * (1 - b)).sum(0).tolist(),
                ratio=np.quantile(ratio, [0.1, 0.5, 0.9]).tolist(),
                better=float(np.mean(np.array(ratio) < 1)),
            )
        # by the ground under the leak, in thirds
        grounds = {}
        for what in ("bright", "strange"):
            v = np.array([k[what] for k in t["leaks"]])
            third = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
            grounds[what] = {
                w: [
                    half(hits(t["ways"][w], c["at"])[third == k], rates)
                    for k in range(3)
                ]
                for w in (rival, net)
            }
        out[name] = dict(
            rival=rival, net=net, leaks=len(a), rates=t["rates"], pairs=one
        ) | dict(grounds=grounds)
        print(name, {f: (v["ratio"], v["better"]) for f, v in one.items()})
    (HERE / "fits/fair.json").write_text(json.dumps(out, allow_nan=False))
