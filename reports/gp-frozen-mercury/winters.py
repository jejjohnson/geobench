"""Five ways to read the journal: learned from every fourth winter, judged on the frozen days of the others.

pixi run dvc repro reports/gp-frozen-mercury/dvc.yaml:winters
"""

import json

import jax
import numpy as np
from model import CONFIG as MODEL
from model import GONE, HERE, SEEN, WAYS, Winters, days_of, hidden, learn

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(way):
    winters = Winters()
    y, kind = winters.journal(way)
    p, bound, message = learn(y[winters.learn], kind[winters.learn])
    f, vf, m, v = (np.asarray(a) for a in jax.vmap(days_of, (0, 0, None))(y, kind, p))
    grid, law = hidden(kind, m, v, p)
    below, mean = law.cumsum(-1), law @ grid
    low, high = (
        grid[np.minimum((below < q).sum(-1), len(grid) - 1)] for q in (0.05, 0.95)
    )
    at = np.clip(np.searchsorted(grid, winters.celsius), 0, len(grid) - 1)[..., None]
    share = np.take_along_axis(below, at, -1)[..., 0]
    density = np.take_along_axis(law, at, -1)[..., 0] / (grid[1] - grid[0])
    filled = np.where(kind == SEEN, y, mean)
    test = ~winters.learn[:, None] & winters.there
    said = dict(way=way, settings=p, bound=bound, message=str(message))
    for name, k in (
        ("frozen", winters.cold & ~winters.forgotten & test),
        ("forgotten", winters.forgotten & test),
    ):
        if name == "frozen" and way == "all":
            continue
        off = (mean - winters.celsius)[k]
        said[name] = dict(
            days=int(k.sum()),
            rmse=float(np.sqrt(np.mean(off**2))),
            bias=float(off.mean()),
            inside=float(((share > 0.05) & (share < 0.95))[k].mean()),
            nats=float(np.log(np.maximum(density[k], 1e-9)).mean()),
        )
    means = np.nanmean(np.where(winters.there, filled, np.nan), 1)
    truth = np.nanmean(winters.celsius, 1)
    off = (means - truth)[~winters.learn]
    said["winter"] = dict(
        bias=float(off.mean()),
        rmse=float(np.sqrt(np.mean(off**2))),
        means=means.tolist(),
        truth=truth.tolist(),
    )
    said["trend"] = float(10 * np.polyfit(winters.year, means, 1)[0])  # °C in ten years
    said["true_trend"] = float(10 * np.polyfit(winters.year, truth, 1)[0])
    if way == "skip":  # no model at all: the mean of the numbers in the journal
        numbers = np.nanmean(np.where(kind == SEEN, y, np.nan), 1)
        said["numbers_trend"] = float(10 * np.polyfit(winters.year, numbers, 1)[0])
    if way == "unsaid":
        frozen = (law * (grid < MODEL["limit"])).sum(
            -1
        )  # the chance that a gap was a frozen day
        gap, why = (kind == GONE) & test, winters.cold
        said["guess"] = dict(
            right=float(((frozen > 0.5) == why)[gap].mean()),
            frozen=frozen[gap].round(3).tolist(),
            was=why[gap].tolist(),
        )
    shown = {}
    for year in CONFIG["shown"]:
        i = int(year - winters.year[0])
        blank, truth = (
            kind[i] != SEEN,
            np.where(winters.there[i], winters.celsius[i], np.nan),
        )
        shown[year] = dict(blank=blank.tolist(), learned=bool(winters.learn[i])) | {
            k: v.tolist()
            for k, v in dict(
                mean=f[i],
                low=low[i],
                high=high[i],
                filled=filled[i],
                truth=truth,
                forgotten=winters.forgotten[i],
                cold=winters.cold[i],
            ).items()
        }
        if way == "unsaid":
            shown[year]["frozen"] = frozen[i].tolist()
    return said | dict(shown=shown)


if __name__ == "__main__":
    from winters import (
        one as job,
    )  # the processes need it from a module, not from the script that runs

    rows = run_jobs(job, [(way,) for way in WAYS], cores=2)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/winters.json").write_text(json.dumps({r["way"]: r for r in rows}))
    for r in rows:
        print(
            r["way"],
            {k: v for k, v in r.items() if k not in ("shown", "winter", "guess")},
            r["winter"]["bias"],
            r["winter"]["rmse"],
            r.get("guess", {}).get("right"),
        )
