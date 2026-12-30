"""The figures of the page on the two routes.

    pixi run dvc repro reports/kern-split-window/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/routes.mjs`.
"""

import json
import sys
from datetime import UTC, datetime

import numpy as np
from model import HERE, NAMES, pixels

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "disk": "What the satellite sees, and the buoys",
    "cold": "How much too cold the satellite is",
    "bend": "What the straight line leaves over",
    "product": "Thirty-five products, or one power",
    "many": "How many columns there are",
    "waves": "A few random waves instead of the RBF",
    "turn": "Who notices when the columns are turned",
    "days": "Each day from the other days",
}
EXAMPLES = CONFIG["examples"]  # pixels to choose from in the figure of the products


if __name__ == "__main__":
    d, said = pixels(), json.loads((HERE / "fits/routes.json").read_text())
    X, y = d["X"], d["y"]
    Z = (X - X.mean(0)) / X.std(0)
    with np.load(HERE / "data/picture.npz") as p:
        disk, row, column = p["picture"], p["row"], p["column"]
    with np.load(HERE / "data/pairs.npz") as q:
        times, used = q["time"], d["used"]
    hour = datetime(
        2021, 3, 15, 15, tzinfo=UTC
    ).timestamp()  # `PICTURE` in fetch_data.py
    shown = used[times == hour]  # the pixels of the picture that count
    now = d["time"] == hour
    with np.load(HERE / "fits/guesses.npz") as g:
        over = {
            k: pack(np.clip(1000 * (g[k] - y), -32000, 32000))
            for k in ("p1", "p2", "p3", "rbf", "path")
        }
    pick = np.random.default_rng(CONFIG["seed"]).permutation(len(y))[:EXAMPLES]
    data = dict(
        disk=dict(size=disk.shape[0], warm=pack(np.where(np.isfinite(disk), 100 * np.nan_to_num(disk), -32000)), row=row[shown].round(2).tolist(), column=column[shown].round(2).tolist(), sea=y[now].round(1).tolist(), seen=X[now, 0].round(1).tolist()),
        names=NAMES, x=[pack(1000 * v) for v in np.c_[X[:, :3], d["slant"] / 10].T], cold=pack(1000 * (y - X[:, 0])), day=pack(d["day"], np.int8), over=over, z=[pack(5000 * np.clip(v, -6, 6)) for v in Z[:, :2].T],
        pick=dict(z=Z[pick].round(4).tolist(), x=np.c_[X[pick, :3], d["slant"][pick]].round(1).tolist(), sea=y[pick].round(1).tolist()),
        N=said["N"], waves=said["waves"], turned=said["turned"], exact=said["error"]["rbf"]["all"],
        error={k: dict(all=v["all"], days=np.round(v["days"], 3).tolist()) for k, v in said["error"].items()}, many=np.bincount(d["day"]).tolist(),
    )  # fmt: skip
    write(HERE, "routes", FIGURES, data)
