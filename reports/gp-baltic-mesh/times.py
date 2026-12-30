"""What one score costs on each mesh of the sea, once the casts are added up. Run it alone on the machine.

    OPENBLAS_NUM_THREADS=1 pixi run python reports/gp-baltic-mesh/times.py

Writes `fits/times.csv`: the best seconds of one score straight from the equation (two factors), of evening out (the
standard deviation of every node), and of adding up all casts, which is needed once.
"""

import model
import numpy as np
import pandas as pd

from geobench.core.timing import best_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


REPEATS = CONFIG["repeats"]


def one(name, places, salt):
    mesh, y = model.mesh(name), salt - salt.mean()
    reach, size, noise = model.FIRST_GUESS
    said = model.listen(model.reads(mesh, places), y)

    def score():
        Q = model.precision(mesh, reach, size)
        return model.score(Q, model.logdet(model.factor(Q)), said, noise)

    lu = model.factor(model.precision(mesh, reach, size))
    row = dict(mesh=name, nodes=len(mesh.nodes), score=best_seconds(score, REPEATS), even=best_seconds(lambda: model.spread(lu), 1),
               casts=best_seconds(lambda: model.listen(model.reads(mesh, places), y), REPEATS))  # fmt: skip
    print(row, flush=True)
    return row


if __name__ == "__main__":
    places, salt, _ = model.casts()
    table = pd.DataFrame(
        [one(name, places, np.asarray(salt)) for name in ("40", "20", "12", "6")]
    )
    table.to_csv(model.HERE / "fits/times.csv", index=False, float_format="%.4g")
