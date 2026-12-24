"""How long one score takes in each form, for `data/times.csv`. Needs pyrox, and a machine that does nothing else.

    XLA_FLAGS=--xla_disable_hlo_passes=constant_folding python time_forms.py ../pyrox/docs/gp times.csv

It runs the code of the tutorial's own pages, in order, and then makes the ring longer with the same
distance between the readings. The flag stops XLA from doing part of the work before the clock starts.
"""

import re
import sys
import time
from pathlib import Path

import jax
import pandas as pd


SIZES = {
    "moment": (508, 1016, 2032, 4064),
    "precision": (508, 2032, 8128),
    "spectral": (508, 2032, 8128, 32512),
    "state": (508, 2032, 8128, 32512),
}


def page_code(folder):
    """What the first two pages define: the readings, the prior and the four forms."""
    names = {}
    for page in ("gp_start.md", "gp_start_forms.md"):
        for block in re.findall(
            r"^```python\n(.*?)^```$",
            (folder / page).read_text(encoding="utf-8"),
            re.S | re.M,
        ):
            exec(compile(block, page, "exec"), names)
    return names


def scores(p, n):
    """One function per form: the readings (n,) to their score."""
    jnp, gl, gi, lx, noise = p["jnp"], p["gl"], p["gi"], p["lx"], p["noise_var"]
    x = jnp.arange(n) * p["RING"] / n
    kernel = p["RingKernel"](p["matern"], p["RING"])

    def spectral(y):
        variance = jnp.fft.fft(kernel(x[:, None], x[:1, None])[:, 0]).real
        noisy = gl.circulant_from_symbol(
            variance + noise, real_output=True, tags=lx.positive_semidefinite_tag
        )
        return gi.log_marginal_likelihood(jnp.zeros(n), noisy, y)

    return {
        "moment": lambda y: (
            p["px"]
            .GPPrior(kernel, x[:, None], jitter=0.0)
            .log_marginal(y, jnp.asarray(noise))
        ),
        "precision": lambda y: p["by_precision"](x, y, jnp.ones(n))[0],
        "spectral": spectral,
        "state": lambda y: p["by_walking"](x, y, jnp.ones(n))[0],
    }


def seconds(function, y):
    """The best of three runs, once compiled."""
    function = jax.jit(function)
    jax.block_until_ready(function(y))
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        jax.block_until_ready(function(y))
        runs.append(time.perf_counter() - start)
    return min(runs)


if __name__ == "__main__":
    p = page_code(Path(sys.argv[1]))
    ring, rows = p["RING"], []
    for form, sizes in SIZES.items():
        for n in sizes:
            p["RING"] = ring * n / 508
            rows.append(
                (form, n, seconds(scores(p, n)[form], p["jnp"].resize(p["y"], n)))
            )
            print(*rows[-1], flush=True)
    pd.DataFrame(rows, columns=["form", "readings", "seconds"]).to_csv(
        sys.argv[2], index=False
    )
