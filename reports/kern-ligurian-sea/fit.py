"""The numbers of the page on base kernels: the settings of each kernel, its two errors, and how rough the surface of the sea is."""

import json

import numpy as np
from model import CENTRE, ELL, HERE, KERNELS, RATIO, START, YEAR, Ridge, buoy, cruises, harmonics


LENGTHS = np.array([0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3, 5])  # years, and without a unit for the periodic kernel
RATIOS = np.array([1e-6, 1e-4, 1e-3, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 10, 100])
ALPHAS = (0.1, 0.3, 1, 3)
LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 96, 168, 336, 720)  # hours


def rmse(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def choose(name, x, y):
    """The settings with the smallest leave-one-out error."""
    found = []
    for extra in ALPHAS if name == "rq" else (None,):
        more = {} if extra is None else {"alpha": extra}
        for ell in LENGTHS:
            k = lambda a, b, ell=ell, more=more: KERNELS[name](a, b, ell, **more)
            found += [(rmse(Ridge(k, x, y, ratio).left_out), float(ell), float(ratio), more, k) for ratio in RATIOS]
    return min(found, key=lambda f: f[0])


def compare():
    year, value, mine = cruises()
    x, y, late, later = year[mine] - CENTRE, value[mine], year[~mine] - CENTRE, value[~mine]
    out = {}
    for name in KERNELS:
        left, ell, ratio, more, k = choose(name, x, y)
        fit = Ridge(k, x, y, ratio)
        error = fit(late) - later
        out[name] = dict(ell=ell, ratio=ratio, **more, size=float(fit.size), noise=float(fit.noise), left_out=left, later=rmse(error), first=rmse(error[late < 3]), condition=float(np.linalg.cond(k(x, x) + ratio * np.eye(len(x)))))
    # the kernels of the smoothness step, all with the same two settings
    same = {}
    for name in ("matern12", "matern32", "matern52", "rbf"):
        fit = Ridge(lambda a, b, k=KERNELS[name]: k(a, b, ELL), x, y, RATIO)
        same[name] = dict(left_out=rmse(fit.left_out), later=rmse(fit(late) - later))
    waves = np.linalg.lstsq(harmonics(year[mine]), y, rcond=None)[0]
    H = harmonics(year[mine])
    lever = np.einsum("ij,jk,ik->i", H, np.linalg.inv(H.T @ H), H)
    out["waves"] = dict(left_out=rmse((H @ waves - y) / (1 - lever)), later=rmse(harmonics(year[~mine]) @ waves - later))
    out["mean"] = dict(left_out=rmse((y - y.mean()) * len(y) / (len(y) - 1)), later=rmse(y.mean() - later))
    return dict(n=int(mine.sum()), later=int((~mine).sum()), mean=float(y.mean()), spread=float(y.std()), gap=float(np.median(np.diff(year[mine])) * YEAR), longest=float(np.diff(year[mine]).max() * YEAR), same=same, kernels=out)


def roughness(until=np.inf):
    """Half of the mean squared change of the buoy's temperature over a lag, after the season is taken out."""
    hour, value = buoy()
    early = START + hour / 24 / YEAR < until
    hour, value = hour[early], value[early]
    A = np.column_stack([harmonics(hour / 24 / YEAR, 3), hour / 24 / YEAR - 60])
    rest = value - A @ np.linalg.lstsq(A, value, rcond=None)[0]
    row = np.full(hour[-1] - hour[0] + 1441, np.nan)
    row[hour - hour[0]] = rest
    half = {lag: float(np.nanmean((row[lag:] - row[:-lag]) ** 2) / 2) for lag in LAGS}
    slope = lambda a, b: float(np.log(half[b] / half[a]) / np.log(b / a))
    # one Matérn 1/2 through it: v (1 - exp(-lag / ell)) + the part that changes within hours
    lags = np.array([lag for lag in LAGS if lag >= 24])
    seen = np.array([half[lag] for lag in lags])
    tries = [(rmse(np.log(v * (1 - np.exp(-lags / 24 / ell)) + c) - np.log(seen)), v, ell, c) for v in np.arange(0.8, 2, 0.05) for ell in np.arange(3, 25, 0.5) for c in (0, 0.02, 0.04, 0.06)]
    _, v, ell, c = min(tries)
    return dict(half=half, slope=slope(24, 168), slopes=dict(day_to_four=slope(24, 96), day_to_fortnight=slope(24, 336)), spread=float(rest.std()), matern=dict(variance=float(v), days=float(ell), quick=float(c)), hours=len(hour))


if __name__ == "__main__":
    said = dict(compare=compare(), roughness=roughness(), before_2012=roughness(2012)["matern"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/base.json").write_text(json.dumps(said, indent=1) + "\n")
    for k, v in said["compare"].pop("kernels").items():
        print(k, {a: (round(b, 3) if isinstance(b, float) and b < 1e5 else b) for a, b in v.items()})
    print(said)
