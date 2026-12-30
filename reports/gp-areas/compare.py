"""This report's fit against pyrox-lgm, which is what the tutorial calls. Prints the gaps and saves nothing.

    PYTHONPATH=../geobench/src uv run --package pyrox-lgm --with pandas --with pyyaml python ../geobench/reports/gp-areas/compare.py      # from a clone of pyrox

Both fit the BYM2 to the first record of every tenth day. The report averages over a full grid of small dense
matrices, pyrox-lgm over a few points with a sparse precision. The shares differ by at most 2.3 points, and
the error bars (in logits) by 4 %.
"""

import jax
import kernellib as kl
import numpy as np
import pandas as pd
import pyrox_lgm as lgm
from model import HERE, counts, map_of_seas


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    outlines, part, _ = map_of_seas()
    links, (n, y, _) = np.array(outlines["links"]), counts(10)
    seas = kl.graph_from_edges(links[:, 0], links[:, 1], len(part))
    model = lgm.LGM(
        components=(lgm.IID(part.max() + 1, name="part"), lgm.BYM2(seas, name="sea")),
        fixed=lgm.FixedEffects(("intercept",)),
        likelihood=lgm.Binomial(),
    )
    seen = n > 0
    data = {
        "y": y[seen],
        "n_trials": n[seen],
        "part": part[seen],
        "sea": np.arange(len(part))[seen],
    }
    mean, var = lgm.inla(model, data).predict_moments(
        {"part": part, "sea": np.arange(len(part))}
    )
    ours = pd.read_csv(HERE / "fits/seas.csv")
    share, ours_share = (
        1 / (1 + np.exp(-np.asarray(eta))) for eta in (mean, ours.tenth_both_eta)
    )
    print("largest gap of a share:", np.abs(share - ours_share).max())
    print(
        "ratio of the error bars:",
        (np.sqrt(np.asarray(var)) / ours.tenth_both_eta_sd)
        .agg(["min", "max"])
        .tolist(),
    )
