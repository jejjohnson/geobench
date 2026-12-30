"""The numbers of the page on the two dials. About a minute and a half on four cores."""

import json
import time

import numpy as np
from ridge import (
    HERE,
    bell,
    both,
    drawn,
    guess,
    left_days,
    line,
    on_itself,
    pixels,
    some,
)

from geobench.tutorials.kernels import rbf, standardise
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = tuple(2.0**k for k in range(*CONFIG["log2_lengths"]))
RIDGES = tuple(10.0**k for k in range(*CONFIG["log10_ridges"]))
SHOWN = CONFIG["shown"]  # pixels for the map of the dials
SIZES = CONFIG["sizes"]
DRAWS = CONFIG["draws"]
FAR = CONFIG["far"]  # degrees: learn below, guess above


if __name__ == "__main__":
    began = time.perf_counter()
    d = pixels()
    small = some(d, SHOWN)
    y = small["y"]
    Z = standardise(small["X"], small["X"])[0]
    said = dict(
        N=len(d["y"]),
        shown=SHOWN,
        lengths=LENGTHS,
        ridges=RIDGES,
        seen=[],
        one_out=[],
        free=[],
        days=[],
        values=[],
    )
    for length in LENGTHS:
        table, values = on_itself(rbf(Z, Z, length), y, RIDGES)
        said["seen"].append(table[:, 0].tolist())
        said["one_out"].append(table[:, 1].tolist())
        said["free"].append(table[:, 2].tolist())
        said["values"].append(values[:100].tolist())
        said["days"].append(
            [rms(left_days(small, bell(length), c) - y) for c in RIDGES]
        )
    at = {
        k: np.unravel_index(np.argmin(said[k]), (len(LENGTHS), len(RIDGES)))
        for k in ("one_out", "days")
    }
    said["best"] = {
        k: dict(
            length=LENGTHS[i],
            ridge=RIDGES[j],
            seen=said["seen"][i][j],
            one_out=said["one_out"][i][j],
            days=said["days"][i][j],
            free=said["free"][i][j],
        )
        for k, (i, j) in at.items()
    }
    length, ridge = said["best"]["days"]["length"], said["best"]["days"]["ridge"]
    said["mean"] = rms(y - y.mean())

    # how many pixels are enough: learn from a draw, and always guess all pixels, each day from the other days
    said["sizes"] = []
    for many in SIZES:
        draws = [drawn(d, many, seed) for seed in range(1, DRAWS + 1)]
        said["sizes"].append(
            dict(
                many=many,
                line=[rms(left_days(d, line, 1.0, k) - d["y"]) for k in draws],
                bell=[
                    rms(left_days(d, bell(length), ridge, k) - d["y"]) for k in draws
                ],
            )
        )

    # learn from the middle of the disk, guess the edge
    inside = d["slant"] < FAR
    said["far"] = dict(learn=int(inside.sum()), guess=int((~inside).sum()), slant=FAR)
    said["edges"] = list(range(12, 69, 4))
    bins = np.digitize(d["slant"], said["edges"]) - 1
    said["beyond"] = {}
    for name, kernel, c in (
        ("line", line, 1.0),
        ("short", bell(2.0), 0.01),
        ("bell", bell(length), ridge),
        ("both", both(2.0), 0.1),
    ):
        off = guess(d, inside, np.ones(len(inside), bool), kernel, c) - d["y"]
        new = left_days(d, kernel, c) - d["y"]
        said["beyond"][name] = dict(
            edge=rms(off[~inside]),
            lean=float(off[~inside].mean()),
            bins=[float(off[bins == b].mean()) for b in range(len(said["edges"]) - 1)],
            **dict(zip(("new_days", "new_days_edge"), (rms(new), rms(new[~inside])))),
        )
    (HERE / "fits/dials.json").write_text(json.dumps(said) + "\n")
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    for k in ("seen", "one_out", "days", "free"):
        print(k, "\n", np.array(said[k]))
    print(
        said["best"],
        said["sizes"],
        said["beyond"],
        time.perf_counter() - began,
        sep="\n",
    )
