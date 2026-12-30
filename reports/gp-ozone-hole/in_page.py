"""Seconds and memory of the page's own code on the whole day. A measurement, run once.

    cd ../pyrox && PYTHONPATH=../geobench/src uv run --with pyyaml python ../geobench/reports/gp-ozone-hole/in_page.py docs/gp/gp_lowrank.md kiss

Needs an environment with pyrox-gp. It runs the code blocks of the page in their order, with the readings from
`data/ozone.npz` in place of the download. The second argument is `nystrom` or `kiss` (the map, the error bars and the
score), or `cg` (KISS-GP by conjugate gradients without a preconditioner, stopped after 450 s): one a process, because
the memory is the peak of the process. Appends a row to `data/times.csv`; the seconds include the compilation.
"""

import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
STOP, LIMIT = (
    CONFIG["stop"],
    CONFIG["limit"],
)  # DU (1 % of the spread of the readings), and seconds


def blocks(page):
    """The Python blocks of the page, by a word that only one of them has."""
    found = re.findall(
        r"```python\n(.*?)```", Path(page).read_text(encoding="utf-8"), re.S
    )
    words = dict(
        inputs="def flat(",
        waves="def patterns(",
        nystrom="def spread(",
        day="def summarise(",
        kiss="def grid_product(",
        grid="def summarise_grid(",
    )
    return {
        name: next(block for block in found if word in block)
        for name, word in words.items()
    }


def gradients(jax, jnp, A, y):
    """Plain conjugate gradients: the number of steps, and the typical residual in DU at the end."""

    @jax.jit
    def step(r, p, rr):
        q = A.mv(p)
        r = r - rr / (p @ q) * q
        new = r @ r
        return r, r + new / rr * p, new

    r, p, rr, count, start = y, y, y @ y, 0, time.perf_counter()
    while float(jnp.sqrt(rr / len(y))) > STOP and time.perf_counter() - start < LIMIT:
        r, p, rr = step(r, p, rr)
        count += 1
    return count, float(jnp.sqrt(rr / len(y)))


if __name__ == "__main__":
    page, what = blocks(sys.argv[1]), sys.argv[2]
    # the download block imports NumPy for the others
    space = dict(np=np)
    with np.load(HERE / "data/ozone.npz") as file:
        space.update(
            lat=file["lat"],
            lon=file["lon"],
            ozone=file["ozone"],
            orbit=file["orbit"].astype(int),
        )
    for name in ("inputs", "waves", "nystrom"):
        exec(page[name], space)
    # the functions of the whole day, without its last lines, which run them
    exec(page["day"].split("\nL_B, c =")[0], space)
    steps = residual = None
    start = time.perf_counter()
    if what == "nystrom":
        exec(page["day"], space)
        new = space["jnp"].asarray(
            np.random.default_rng(CONFIG["seed"]).uniform(-3000, 3000, (3025, 2))
        )
        space["jax"].block_until_ready(space["predict"](new, space["L_B"], space["c"]))
    elif what == "kiss":
        # the 5,000 readings of the page's first KISS-GP block set up the grid
        exec(page["kiss"].split("# W: every reading")[0], space)
        exec(page["grid"], space)
        space["jax"].block_until_ready(space["bar"])
    else:
        space.update(
            X=space["jnp"].asarray(space["where"]),
            y_few=space["jnp"].asarray(space["y"]),
        )
        exec(page["kiss"].split("v = solver.solve")[0], space)
        steps, residual = gradients(
            space["jax"], space["jnp"], space["A"], space["y_few"]
        )
    seconds = time.perf_counter() - start
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    places = len(space["Z"]) if what == "nystrom" else space["n"] ** 2
    score = float(space["score"]) if what != "cg" else None
    row = pd.DataFrame(
        [
            dict(
                what=what,
                readings=len(space["y"]),
                places=places,
                seconds=round(seconds, 1),
                memory_gb=round(memory, 2),
                score=score,
                steps=steps,
                residual=residual,
                threads=4,
            )
        ]
    )
    print(row.to_string(index=False))
    file = HERE / "data/times.csv"
    row.to_csv(file, mode="a", header=not file.exists(), index=False)
