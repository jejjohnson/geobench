"""Seconds and memory of the page's own code on all readings. A measurement, run once.

    cd ../pyrox && PYTHONPATH=../geobench/src uv run --with pyyaml python ../geobench/reports/gp-glacier-speed/in_page.py docs/gp/gp_whitened.md

Needs an environment with gaussx and kernellib. It runs the code blocks of the page in their order, with the readings
from `data/speed.npz` in place of the download. Appends the rows to `data/times.csv`; the seconds include the compilation.
"""

import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).parent))
from model import HERE, load, saved_settings, solve, summarise


WORDS = dict(
    model="def k_x(",
    places="def whiten(",
    solve="def summarise(",
    step="blr_full_update",
    bound="def bound_of(",
)


if __name__ == "__main__":
    found = re.findall(
        r"```python\n(.*?)```", Path(sys.argv[1]).read_text(encoding="utf-8"), re.S
    )
    data, usual = load()
    space = dict(
        np=np,
        x=data.x,
        t=data.t,
        y=data.y,
        e=np.sqrt(data.var),
        pair=data.pair,
        place=data.place,
    )
    rows = []
    for name, word in WORDS.items():
        start = time.perf_counter()
        exec(next(block for block in found if word in block), space)
        if name == "solve":
            space["jax"].block_until_ready(space["mean"])
        rows.append(dict(what=name, seconds=time.perf_counter() - start))
    m_w, B = space["m_w"], space["B"]
    np.testing.assert_allclose(
        np.linalg.solve(-2 * space["nat2"], space["nat1"]), m_w, atol=1e-6
    )
    noise = [space[name] for name in ("y", "D")]
    short = float(space["bound"](B, space["b"], space["lost"], *noise))
    long = float(space["bound_of"](m_w, np.linalg.inv(B), data.x, data.t, *noise))
    np.testing.assert_allclose(short, long, rtol=1e-6)
    # the sum over 97 places, in NumPy
    start = time.perf_counter()
    mine = float(
        solve(
            summarise(
                saved_settings(),
                (np.asarray(space["z_x"]), np.asarray(space["z_t"])),
                data,
            )
        )[2]
    )
    rows.append(dict(what="sum over places", seconds=time.perf_counter() - start))
    print(
        "bound",
        short,
        long,
        mine,
        "4 km inland, July 2021:",
        float(space["mean"][0]),
        float(space["var"][0]) ** 0.5,
    )
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    table = (
        pd.DataFrame(rows)
        .assign(
            readings=len(data.y), places=len(m_w), memory_gb=round(memory, 2), threads=4
        )
        .round(dict(seconds=1))
    )
    print(table.to_string(index=False))
    file = HERE / "data/times.csv"
    table.to_csv(file, mode="a", header=not file.exists(), index=False)
