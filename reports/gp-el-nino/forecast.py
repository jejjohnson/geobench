"""Two GPs, "a normal year" and "it stays as it is" forecast the index 1 to 12 months ahead, from every month since the end
of 1979, and get their scores. The GPs' settings come from 1900 to 1979."""

import json

import gaussx_infer as gi
import jax.numpy as jnp
import lineax as lx
import numpy as np
from diagnostix.skill import (
    coverage_gaussian,
    crps_gaussian,
    diebold_mariano,
    effective_sample_size,
    pit_gaussian,
)
from model import KINDS, NAMES, covariance, fit, forecast
from nino import HERE, Record

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEADS, PAST, LEVEL = CONFIG["leads"], CONFIG["past"], CONFIG["level"]


def rivals(record, starts):
    """Mean and standard deviation of the two simple forecasts, each (starts, leads)."""
    y, new = record.y, starts[:, None] + np.arange(1, LEADS + 1)
    same = np.stack(
        [y[new - 12 * k] for k in range(1, CONFIG["normal"] + 1)]
    )  # the same month in the years before
    train = np.flatnonzero(record.train)
    change = np.array([rms(y[train[h:]] - y[train[:-h]]) for h in range(1, LEADS + 1)])
    return dict(
        normal=(same.mean(0), same.std(0, ddof=1)),
        stays=(
            np.repeat(y[starts][:, None], LEADS, 1),
            np.broadcast_to(change, new.shape),
        ),
    )


def scores(mean, std, seen, month):
    """For each lead: the errors, the scores and what the rank histogram counts; coverage also for each calendar month."""
    pit = pit_gaussian(mean, std, seen)
    per_month = np.array(
        [
            [
                coverage_gaussian(
                    mean[:, h],
                    std[:, h],
                    seen[:, h],
                    level=LEVEL,
                    valid=month[:, h] == m,
                )
                for m in range(12)
            ]
            for h in range(LEADS)
        ]
    )
    return dict(
        rmse=[rms(mean[:, h] - seen[:, h]) for h in range(LEADS)], crps=crps_gaussian(mean, std, seen).mean(0).tolist(), std=std.mean(0).tolist(),
        coverage=np.asarray(coverage_gaussian(mean, std, seen, level=LEVEL, axis=0)).tolist(), by_month=per_month.tolist(),
        histogram=[np.histogram(pit[:, h], CONFIG["bins"], (0, 1))[0].tolist() for h in range(LEADS)],
    )  # fmt: skip


if __name__ == "__main__":
    record = Record()
    starts = record.starts(LEADS)
    new = starts[:, None] + np.arange(1, LEADS + 1)
    seen, month = record.y[new], record.month[new]
    made, out = {}, dict(starts=starts.tolist(), models={}, settings={})
    for kind in KINDS:
        s, total = fit(kind, record)
        mean, C = forecast(kind, s, record, starts, PAST, LEADS)
        made[kind] = mean, np.sqrt(np.diagonal(C, axis1=1, axis2=2))
        now, spread = forecast(
            kind, s, record, np.array([len(record.y) - 1]), PAST, LEADS
        )
        out["settings"][kind] = dict(
            logs=s.tolist(),
            evidence=total,
            now=now[0].tolist(),
            now_std=np.sqrt(np.diag(spread[0])).tolist(),
            **dict(zip(NAMES, np.exp(s).tolist(), strict=True)),
        )
        # an easier exam: hide one month of the test years, and keep both of its neighbours
        y, A = (
            record.y[starts + 1],
            covariance(kind, s, record, starts[0] + 1, len(starts)),
        )
        hidden = gi.leave_one_out_cv(
            lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag),
            jnp.asarray(y),
            diag_inv_method="cholesky",
        )
        out["settings"][kind]["left_out"] = rms(np.asarray(hidden.loo_means) - y)
        print(
            kind,
            "evidence",
            round(total, 1),
            dict(zip(NAMES, np.exp(s).round(3).tolist(), strict=True)),
            "now",
            now[0].round(1),
            "one month hidden",
            round(out["settings"][kind]["left_out"], 2),
        )
    made |= rivals(record, starts)
    out["now"] = {
        k: dict(now=m[0].tolist(), now_std=np.asarray(s)[0].tolist())
        for k, (m, s) in rivals(record, np.array([len(record.y) - 1])).items()
    }
    crps = {k: crps_gaussian(*v, seen) for k, v in made.items()}
    for k, (mean, std) in made.items():
        out["models"][k] = scores(mean, std, seen, month) | dict(
            mean_all=mean.round(3).tolist(), std_all=std.round(3).tolist()
        )
        m = out["models"][k]
        for h in (0, 2, 5, 8, 11):
            print(
                f"{k:7s} {h + 1:2d} months: error {m['rmse'][h]:.2f}, said {m['std'][h]:.2f}, crps {m['crps'][h]:.3f}, coverage {m['coverage'][h]:.3f}, by month {min(m['by_month'][h]):.2f} to {max(m['by_month'][h]):.2f}",
                m["histogram"][h],
            )
    # is the season worth it? errors of neighbouring starts overlap, so 552 forecasts are far fewer independent ones
    out["compared"] = []
    for other in ("calm", "normal"):
        for h in range(LEADS):
            a, b = crps["season"][:, h], crps[other][:, h]
            test = diebold_mariano(a, b, horizon=h + 1, power=1.0)
            out["compared"].append(
                dict(
                    other=other,
                    lead=h + 1,
                    gain=float((b - a).mean()),
                    statistic=float(test.statistic),
                    worth=float(effective_sample_size(b - a)),
                )
            )
            if h in (0, 2, 5, 8, 11):
                print(
                    "season against",
                    other,
                    {
                        k: round(v, 3) if isinstance(v, float) else v
                        for k, v in out["compared"][-1].items()
                    },
                )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/forecast.json").write_text(json.dumps(out))
