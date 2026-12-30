"""A second layer that nobody measures: does it help along a line across the front?

    pixi run dvc repro reports/gp-many-functions/dvc.yaml:hidden_bend

Eleven lines of NOAA's map from south to north, 16 of the 48 temperatures of each to learn from and the
rest to score. `one`: a GP with one width. `bent`: the same GP on an axis x + g(x), where g is a GP too and
its best value is learned with the settings. It lost, and `fits/hidden_bend.csv` keeps by how much.
"""

import numpy as np
import pandas as pd
from model import HERE
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NODES = np.linspace(
    *CONFIG["nodes"]
)  # where g is described, in units of 2° of latitude from 36° N
CENTRE, WIDTH = (
    np.log(CONFIG["centre"]),
    np.array(CONFIG["width"]),
)  # size, width and noise of the outer GP
CENTRE_BEND, WIDTH_BEND = (
    np.log(CONFIG["centre_bend"]),
    CONFIG["width_bend"],
)  # size and width of g
JITTER = CONFIG["jitter"]


def kernel(a, b, width):
    return matern(np.abs(a[:, None] - b[None]), width, 2.5)


def outer(p, h, y):
    """The factor, the weights and the penalised score of a GP at the inputs `h`."""
    size, width, noise = np.exp(p)
    L = cholesky(
        size**2 * kernel(h, h, width) + (noise**2 + JITTER) * np.eye(len(h)), lower=True
    )
    alpha = cho_solve((L, True), y)
    return (
        L,
        alpha,
        -0.5 * y @ alpha
        - np.log(np.diag(L)).sum()
        - 0.5 * np.sum(((p - CENTRE) / WIDTH) ** 2),
    )


def predict(p, h, y, new):
    size, width, noise = np.exp(p)
    L, alpha, _ = outer(p, h, y)
    cross = size**2 * kernel(h, new, width)
    half = solve_triangular(L, cross, lower=True)
    return cross.T @ alpha, size**2 - (half**2).sum(0) + noise**2


def bend(white, q, x):
    size, width = np.exp(q)
    L = cholesky(kernel(NODES, NODES, width) + JITTER * np.eye(len(NODES)), lower=True)
    return x + size * kernel(x, NODES, width) @ solve_triangular(
        L.T, white, lower=False
    )


def fit(loss, start):
    return minimize(
        loss, start, method="L-BFGS-B", options=dict(maxiter=400, maxfun=40000)
    ).x


if __name__ == "__main__":
    table, found = pd.read_csv(HERE / "data/temperature.csv"), []
    for lon in np.sort(table["lon"].unique())[6::4]:
        line = table[table["lon"] == lon].sort_values("lat")
        x, y, seen = (
            (line["lat"].to_numpy() - 36) / 2,
            (line["temp_c"].to_numpy() - 14) / 6,
            np.arange(len(line)) % 3 == 1,
        )
        p = fit(lambda u: -outer(u, x[seen], y[seen])[2], CENTRE)

        def loss(u):
            p, q, white = u[:3], u[3:5], u[5:]
            return (
                -outer(p, bend(white, q, x[seen]), y[seen])[2]
                + 0.5 * white @ white
                + 0.5 * np.sum(((q - CENTRE_BEND) / WIDTH_BEND) ** 2)
            )

        u = fit(loss, np.concatenate([p, CENTRE_BEND, np.full(len(NODES), 0.01)]))
        at = bend(u[5:], u[3:5], x)
        for name, (mean, var) in (
            ("one", predict(p, x[seen], y[seen], x[~seen])),
            ("bent", predict(u[:3], at[seen], y[seen], at[~seen])),
        ):
            miss, sd = 6 * (y[~seen] - mean), 6 * np.sqrt(var)
            found.append(
                dict(
                    lon=lon,
                    model=name,
                    error=np.sqrt(np.mean(miss**2)),
                    bar=np.sqrt(np.mean(sd**2)),
                    inside_two=np.mean(np.abs(miss) < 2 * sd),
                    log_score=np.mean(
                        -0.5 * (miss / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)
                    ),
                )
            )
    found = pd.DataFrame(found)
    found.to_csv(HERE / "fits/hidden_bend.csv", index=False, float_format="%.4g")
    print(
        found.groupby("model")
        .agg(
            error=("error", lambda e: np.sqrt(np.mean(e**2))),
            bar=("bar", "mean"),
            inside=("inside_two", "mean"),
            score=("log_score", "mean"),
        )
        .round(2)
    )
