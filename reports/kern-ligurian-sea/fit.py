"""The numbers of the page on base kernels: the settings of each kernel, its two errors, and how rough the surface of the sea is."""

import json

import numpy as np
from model import CENTRE, ELL, HERE, RATIO, START, YEAR, buoy, cruises

from geobench.tutorials.kernels import KERNELS, KernelRidge, yearly_waves
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = np.array(
    CONFIG["lengths"]
)  # years, and without a unit for the periodic kernel
RATIOS = np.array(CONFIG["ratios"])
ALPHAS = CONFIG["alphas"]
LAGS = CONFIG["lags"]  # hours


def choose(name, x, y):
    """The settings with the smallest leave-one-out error."""
    found = []
    for extra in ALPHAS if name == "rq" else (None,):
        more = {} if extra is None else {"alpha": extra}
        for ell in LENGTHS:
            k = lambda a, b, ell=ell, more=more: KERNELS[name](a, b, ell, **more)
            found += [
                (
                    rms(KernelRidge(k, x, y, ratio).left_out),
                    float(ell),
                    float(ratio),
                    more,
                    k,
                )
                for ratio in RATIOS
            ]
    return min(found, key=lambda f: f[0])


def compare():
    year, value, mine = cruises()
    x, y, late, later = (
        year[mine] - CENTRE,
        value[mine],
        year[~mine] - CENTRE,
        value[~mine],
    )
    out = {}
    for name in KERNELS:
        left, ell, ratio, more, k = choose(name, x, y)
        fit = KernelRidge(k, x, y, ratio)
        error = fit(late) - later
        out[name] = dict(
            ell=ell,
            ratio=ratio,
            **more,
            size=float(fit.size),
            noise=float(fit.noise),
            left_out=left,
            later=rms(error),
            first=rms(error[late < 3]),
            condition=float(np.linalg.cond(k(x, x) + ratio * np.eye(len(x)))),
        )
    # the kernels of the smoothness step, all with the same two settings
    same = {}
    for name in ("matern12", "matern32", "matern52", "rbf"):
        fit = KernelRidge(lambda a, b, k=KERNELS[name]: k(a, b, ELL), x, y, RATIO)
        same[name] = dict(left_out=rms(fit.left_out), later=rms(fit(late) - later))
    waves = np.linalg.lstsq(yearly_waves(year[mine]), y, rcond=None)[0]
    H = yearly_waves(year[mine])
    lever = np.einsum("ij,jk,ik->i", H, np.linalg.inv(H.T @ H), H)
    out["waves"] = dict(
        left_out=rms((H @ waves - y) / (1 - lever)),
        later=rms(yearly_waves(year[~mine]) @ waves - later),
    )
    out["mean"] = dict(
        left_out=rms((y - y.mean()) * len(y) / (len(y) - 1)),
        later=rms(y.mean() - later),
    )
    return dict(
        n=int(mine.sum()),
        later=int((~mine).sum()),
        mean=float(y.mean()),
        spread=float(y.std()),
        gap=float(np.median(np.diff(year[mine])) * YEAR),
        longest=float(np.diff(year[mine]).max() * YEAR),
        same=same,
        kernels=out,
    )


def roughness(until=np.inf):
    """Half of the mean squared change of the buoy's temperature over a lag, after the season is taken out."""
    hour, value = buoy()
    early = START + hour / 24 / YEAR < until
    hour, value = hour[early], value[early]
    A = np.column_stack([yearly_waves(hour / 24 / YEAR, 3), hour / 24 / YEAR - 60])
    rest = value - A @ np.linalg.lstsq(A, value, rcond=None)[0]
    row = np.full(hour[-1] - hour[0] + 1441, np.nan)
    row[hour - hour[0]] = rest
    half = {lag: float(np.nanmean((row[lag:] - row[:-lag]) ** 2) / 2) for lag in LAGS}
    slope = lambda a, b: float(np.log(half[b] / half[a]) / np.log(b / a))
    # one Matérn 1/2 through it: v (1 - exp(-lag / ell)) + the part that changes within hours
    lags = np.array([lag for lag in LAGS if lag >= 24])
    seen = np.array([half[lag] for lag in lags])
    tries = [
        (rms(np.log(v * (1 - np.exp(-lags / 24 / ell)) + c) - np.log(seen)), v, ell, c)
        for v in np.arange(*CONFIG["variances"])
        for ell in np.arange(*CONFIG["days"])
        for c in CONFIG["quick"]
    ]
    _, v, ell, c = min(tries)
    return dict(
        half=half,
        slope=slope(24, 168),
        slopes=dict(day_to_four=slope(24, 96), day_to_fortnight=slope(24, 336)),
        spread=float(rest.std()),
        matern=dict(variance=float(v), days=float(ell), quick=float(c)),
        hours=len(hour),
    )


if __name__ == "__main__":
    said = dict(
        compare=compare(), roughness=roughness(), before_2012=roughness(2012)["matern"]
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/base.json").write_text(json.dumps(said, indent=1) + "\n")
    for k, v in said["compare"].pop("kernels").items():
        print(
            k,
            {
                a: (round(b, 3) if isinstance(b, float) and b < 1e5 else b)
                for a, b in v.items()
            },
        )
    print(said)
