"""One score of the full problem with pyrox-lgm, against `model.py`. Prints the scores, the time and the memory.

Run it by hand, in an environment that has pyrox-lgm (with jejjohnson/pyrox#681) and pandas:

    python reports/gp-space-time/in_pyrox.py blocks

gaussx (0.10) factors a matrix in dense blocks when the band wastes little storage. For this matrix the band
misses the limit by 10 %, and gaussx goes column by column. `blocks` raises the limit for this run; without it
we stopped the program after 28 minutes.
"""

import json
import resource
import sys
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import numpy as np
import pyrox_lgm as lgm
from gaussx_linalg._sparse import _symbolic
from model import HERE, NT, NX, NY, STEP, H, Solved, Tracks, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
LIMIT = CONFIG[
    "limit"
]  # entries of the blocks for each entry of the factor; gaussx has 4


def prefer_blocks():
    first = _symbolic.SymbolicCholesky.__init__

    def init(self, *args, **options):
        first(self, *args, **options)
        self.banded = (
            self.banded or 2 * self.num_blocks * self.block_size**2 <= LIMIT * self.nnz
        )

    _symbolic.SymbolicCholesky.__init__ = init


if __name__ == "__main__":
    if "blocks" in sys.argv:
        prefer_blocks()
    table, s = (
        readings(),
        json.loads((HERE / "fits/settings.json").read_text())["settings"],
    )
    days, passes, row = (
        table["day"].to_numpy(),
        table["pass"].to_numpy(),
        np.arange(len(table)),
    )
    space = lgm.SPDE(grid=(NX, NY), spacing=H, name="space")
    sea = lgm.Kronecker(space, lgm.AR1(NT, name="time"), name="sea")
    prior = lgm.LGMPrior((sea, lgm.IID(int(passes.max()) + 1, name="pass")))
    before = np.minimum((days // STEP).astype(int), NT - 2)
    late = days / STEP - before
    in_time = gl.SparseOperator.from_coo(
        np.tile(row, 2),
        np.r_[before, before + 1],
        jnp.r_[1 - late, late],
        (len(days), NT),
    )
    on_sea = gl.row_kron(space.project_points(table[["x", "z"]].to_numpy()), in_time)
    seen = gl.SparseOperator.from_coo(
        np.r_[on_sea.pattern.rows, row],
        np.r_[on_sea.pattern.cols, sea.n_nodes + passes],
        jnp.r_[on_sea.values, jnp.ones(len(days))],
        (len(days), prior.n_latent),
    )
    theta = {
        "sea.space_range_sigma": jnp.array([s["range"], s["size"]]),
        "sea.time_rho": jnp.exp(-STEP / s["memory"]),
        "pass.tau": 1 / s["offset"] ** 2,
    }
    for turn in ("first", "again"):
        begin = time.perf_counter()
        score = float(
            prior.log_marginal(
                theta,
                {"y": jnp.asarray(table["y"].to_numpy())},
                s["noise"] ** 2,
                projector=seen,
            )
        )
        print(
            turn,
            score,
            round(time.perf_counter() - begin, 1),
            "s,",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
            "GB",
        )
    print("model.py", Solved(s, Tracks(table)).score)
