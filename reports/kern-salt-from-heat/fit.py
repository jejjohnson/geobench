"""The numbers of the page on kernels with many outputs."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


os.environ.setdefault(
    "OMP_NUM_THREADS", "1"
)  # four fits at the same time, one core each
import numpy as np  # noqa: E402
from output import EVERY, HERE, MODELS, kernel, series, stack  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402
from scipy.optimize import minimize  # noqa: E402


CONFIG = read_settings(__file__)


DEPTHS = CONFIG["depths"]
TINY = CONFIG["tiny"]


def evidence(parts, X, o, y):
    L = np.linalg.cholesky(kernel(parts, X, o, X, o) + TINY * np.eye(len(X)))
    u = solve_triangular(L, y, lower=True)
    return float(
        -0.5 * u @ u - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)
    )


def one_fit(job):
    """Learn the settings from all temperatures and one salinity in six, and guess the other salinities."""
    depth, name, offset = job
    X, o, y, hidden, (mean, size) = stack(depth, offset)
    x, _, S = series(depth)
    start, build = MODELS[name]
    linear = np.array([k.startswith("a_") for k in start])  # these may be negative
    settings = lambda t: dict(
        zip(start, np.where(linear, t, np.exp(np.clip(t, -5, 3))))
    )

    def loss(t):
        try:
            return -evidence(build(**settings(t)), X, o, y)
        except np.linalg.LinAlgError:
            return 1e9

    t0 = np.array(
        [v if l else np.log(v) for v, l in zip(start.values(), linear)], float
    )
    found = minimize(loss, t0, method="L-BFGS-B", bounds=[(-5, 3)] * len(t0))
    q = {k: float(f"{v:.4g}") for k, v in settings(found.x).items()}
    parts = build(**q)
    ones = np.ones(hidden.sum(), int)
    K, across = (
        kernel(parts, X, o, X, o) + TINY * np.eye(len(X)),
        kernel(parts, x[hidden], ones, X, o),
    )
    G = np.linalg.solve(K, across.T)
    e = mean + size * y @ G - S[hidden]
    v = size**2 * (
        np.diag(kernel(parts, x[hidden], ones, x[hidden], ones))
        - np.einsum("ij,ji->i", across, G)
    )
    return dict(
        depth=depth,
        model=name,
        offset=offset,
        settings=q,
        evidence=evidence(parts, X, o, y),
        error=e.tolist(),
        held=float((abs(e) < 1.645 * np.sqrt(v)).mean()),
    )


def simple(depth):
    """Without a kernel: a line through temperature and salinity, straight lines in time, and the mean."""
    x, T, S = series(depth)
    line, time, mean, slopes = [], [], [], []
    for offset in range(EVERY):
        seen = np.arange(len(x)) % EVERY == offset
        slope, zero = np.polyfit(T[seen], S[seen], 1)
        slopes.append(float(slope))
        line.append(slope * T[~seen] + zero - S[~seen])
        time.append(np.interp(x[~seen], x[seen], S[seen]) - S[~seen])
        mean.append(S[seen].mean() - S[~seen])
    return dict(
        line=rms(np.concatenate(line)),
        time=rms(np.concatenate(time)),
        mean=rms(np.concatenate(mean)),
        slopes=slopes,
        line_offsets=[rms(e) for e in line],
        time_offsets=[rms(e) for e in time],
        cruises=len(x),
        correlation=float(np.corrcoef(T, S)[0, 1]),
        spread=[float(T.std()), float(S.std())],
    )


if __name__ == "__main__":
    jobs = [
        (z, name, offset) for z in DEPTHS for name in MODELS for offset in range(EVERY)
    ]
    with ProcessPoolExecutor(4) as pool:
        fits = list(pool.map(one_fit, jobs))
    said = {}
    for z in DEPTHS:
        said[z] = dict(simple=simple(z), models={})
        for name in MODELS:
            mine = [f for f in fits if f["depth"] == z and f["model"] == name]
            said[z]["models"][name] = dict(
                error=rms(np.concatenate([f["error"] for f in mine])),
                held=float(np.mean([f["held"] for f in mine])),
                evidence=float(np.mean([f["evidence"] for f in mine])),
                offsets=[
                    dict(
                        settings=f["settings"],
                        error=rms(f["error"]),
                        evidence=f["evidence"],
                    )
                    for f in mine
                ],
            )
    (HERE / "fits/output.json").write_text(json.dumps(said, indent=1) + "\n")
    for z in DEPTHS:
        print(
            z,
            {
                k: v if isinstance(v, int) else np.round(v, 4).tolist()
                for k, v in said[z]["simple"].items()
            },
        )
        for name, m in said[z]["models"].items():
            print(
                "  ",
                name,
                round(1000 * m["error"], 2),
                round(m["held"], 3),
                round(m["evidence"], 1),
                [round(1000 * f["error"], 1) for f in m["offsets"]],
                m["offsets"][3]["settings"],
            )
