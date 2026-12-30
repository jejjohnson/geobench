"""The numbers of the page on kernels from frequencies."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


os.environ.setdefault(
    "OMP_NUM_THREADS", "1"
)  # four models at the same time, one core each
import numpy as np  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from spectrum import (
    GAP,
    HERE,
    INERTIAL,
    LEARN,
    LONG,
    MODELS,
    TEST,
    beat,
    rough,
    windows,
)  # noqa: E402


CONFIG = read_settings(__file__)


T = np.arange(LONG) / 24  # days
HIDDEN = np.zeros(LONG, bool)
HIDDEN[GAP] = True


def evidence(k, noise, data):
    """How likely the windows are, each around its own mean, in nats."""
    whole, total = np.linalg.cholesky(k(T, T) + noise**2 * np.eye(LONG)), 0.0
    for _, y in data:
        g = np.isfinite(y)
        L = (
            whole
            if g.all()
            else np.linalg.cholesky(k(T[g], T[g]) + noise**2 * np.eye(g.sum()))
        )
        u = solve_triangular(L, y[g] - y[g].mean(), lower=True)
        total -= (
            0.5 * u @ u + np.log(np.diag(L)).sum() + 0.5 * len(u) * np.log(2 * np.pi)
        )
    return total


def model(name):
    """Learn the settings from the first five summers, then fill 36 hours in each window of the next three."""
    k, *starts = MODELS[name]
    learn, test = windows(LEARN), windows(TEST)
    loss = lambda t: (
        -evidence(lambda a, b: k(a, b, *np.exp(t[:-1])), np.exp(t[-1]), learn)
    )
    tries = []
    for start in starts:
        middle = np.log([*start, 0.05])
        tries.append(
            minimize(
                loss,
                middle,
                method="L-BFGS-B",
                bounds=[(m - 2.5, m + 2.5) for m in middle],
                options=dict(maxiter=60),
            )
        )
    found = min(tries, key=lambda t: t.fun)
    *q, noise = (float(f"{v:.3g}") for v in np.exp(found.x))
    error, inside, nats = [], [], []
    for _, y in test:
        g = np.isfinite(y)
        a, b = g & ~HIDDEN, g & HIDDEN
        K, across = k(T[a], T[a], *q) + noise**2 * np.eye(a.sum()), k(T[b], T[a], *q)
        G = np.linalg.solve(K, across.T)
        guess = y[a].mean() + (y[a] - y[a].mean()) @ G
        v = np.diag(k(T[b], T[b], *q)) - np.einsum("ij,ji->i", across, G) + noise**2
        e = guess - y[b]
        error.append(e)
        inside.append(abs(e) < 1.645 * np.sqrt(v))
        nats.append(-0.5 * (e**2 / v + np.log(2 * np.pi * v)))
    return name, dict(
        settings=q,
        noise=noise,
        evidence=float(evidence(lambda a, b: k(a, b, *q), noise, learn)),
        error=rms(np.concatenate(error)),
        held=float(np.concatenate(inside).mean()),
        nats=float(np.concatenate(nats).mean()),
        windows=[rms(e) for e in error],
    )


def line():
    """A straight line over the gap, alone and with the mean day of the window's other hours on top."""
    alone, with_day = [], []
    for _, y in windows(TEST):
        a, b = np.isfinite(y) & ~HIDDEN, np.isfinite(y) & HIDDEN
        across = np.interp(T, T[a], y[a])
        left, right = (
            across[GAP.start - 3 : GAP.start].mean(),
            across[GAP.stop : GAP.stop + 3].mean(),
        )
        straight = np.interp(T, [T[GAP.start - 2], T[GAP.stop + 1]], [left, right])
        slow = np.convolve(
            np.pad(across, 12, mode="edge"),
            np.r_[0.5, np.ones(23), 0.5] / 24,
            mode="valid",
        )
        day = np.array(
            [(y - slow)[a & (np.arange(LONG) % 24 == h)].mean() for h in range(24)]
        )[np.arange(LONG) % 24]
        ends = (
            day[GAP.start - 3 : GAP.start].mean(),
            day[GAP.stop : GAP.stop + 3].mean(),
        )
        alone.append((straight - y)[b])
        with_day.append(
            (
                straight
                + day
                - np.interp(T, [T[GAP.start - 2], T[GAP.stop + 1]], ends)
                - y
            )[b]
        )
    return dict(
        line=rms(np.concatenate(alone)),
        line_day=rms(np.concatenate(with_day)),
        line_windows=[rms(e) for e in alone],
        line_day_windows=[rms(e) for e in with_day],
    )


def through_window(K):
    """The mean spectrum that windows with the covariance K show: their mean and slope are taken out, and their ends are soft."""
    n = len(K)
    line_ = np.linalg.qr(np.column_stack([np.ones(n), np.arange(n)]))[0]
    soft = np.hanning(n)
    A = np.fft.rfft(soft[:, None] * (np.eye(n) - line_ @ line_.T), axis=0)
    return np.einsum("ij,ij->i", A @ K, A.conj()).real / (soft**2).sum() / 24


def measured(part, n=480):
    """The mean spectrum of windows of 20 days from the years to learn from, in °C² for each cycle per day."""
    t, soft, all_ = np.arange(n), np.hanning(n), []
    for _, y in windows(LEARN, part, n // 2, n):
        g = np.isfinite(y)
        y = np.interp(t, t[g], y[g])
        y = (y - np.polyval(np.polyfit(t, y, 1), t)) * soft
        all_.append(abs(np.fft.rfft(y)) ** 2 / (soft**2).sum() / 24)
    f, power = np.fft.rfftfreq(n) * 24, np.mean(all_, 0)
    calm = ((f > 0.3) & (f < 0.8)) | (
        (f > 2.2) & (f < 6)
    )  # without the day and what is next to it
    return dict(
        frequency=f[1:].tolist(),
        power=power[1:].tolist(),
        windows=len(all_),
        slope=float(np.polyfit(np.log(f[calm]), np.log(power[calm]), 1)[0]),
        peak=float(power[20] / power[[18, 22]].mean()),
        share=float(power[19:22].sum() / power[1:].sum()),
        share_fast=float(power[19:22].sum() / power[f > 0.5].sum()),
    )


def expected(settings, noise, n=480):
    """What the same windows would show if the kernel with a day were true: its two parts, and all of it."""
    t = np.arange(n) / 24
    s, m, s1, m1 = settings
    tail, day = rough(t, t, s, m), beat(t, t, s1, m1)
    return {
        k: through_window(K)[1:].tolist()
        for k, K in dict(
            tail=tail, day=day, all=tail + day + noise**2 * np.eye(n)
        ).items()
    }


def mean_day():
    """The mean summer day of the first five summers, around the daily mean, for each hour UTC."""
    days = np.concatenate(
        [(y - np.nanmean(y)).reshape(-1, 24) for _, y in windows(LEARN)]
    )
    days = days - np.nanmean(days, 1, keepdims=True)
    return dict(
        mean=np.nanmean(days, 0).tolist(),
        low=np.nanquantile(days, 0.1, 0).tolist(),
        high=np.nanquantile(days, 0.9, 0).tolist(),
        days=len(days),
    )


def random_waves():
    """How far the kernel from R random waves is from its target: the largest error over ten days, the mean of 200 tries."""
    rng, lag, out = np.random.default_rng(CONFIG["seed"]), T[:, None], {}
    exact = rough(T, T[:1], 1.0, 4.0)[:, 0]
    for R in (10, 100, 1000, 10000):
        f = rng.standard_cauchy((200, R)) / (
            2 * np.pi * 4.0
        )  # the spectrum of a Matérn 1/2 is a Cauchy law
        out[R] = float(
            np.mean([abs(np.cos(2 * np.pi * lag * w).mean(1) - exact).max() for w in f])
        )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        said = dict(models=dict(pool.map(model, MODELS)))
    said |= dict(
        learn=len(windows(LEARN)),
        test=len(windows(TEST)),
        inertial=float(INERTIAL),
        **line(),
        summer=measured((0.42, 0.72)),
        expected=expected(
            said["models"]["day"]["settings"], said["models"]["day"]["noise"]
        ),
        winter=measured((0.0, 0.25)),
        day=mean_day(),
        random=random_waves(),
    )
    (HERE / "fits/spectrum.json").write_text(json.dumps(said, indent=1) + "\n")
    for k, v in said["models"].items():
        print(
            k,
            {
                a: b if a == "settings" else round(b, 3)
                for a, b in v.items()
                if a != "windows"
            },
        )
    print(
        {k: v for k, v in said.items() if isinstance(v, (int, float))},
        said["random"],
        *(
            {k: v for k, v in said[s].items() if k not in ("frequency", "power")}
            for s in ("summer", "winter")
        ),
    )
    print(np.round(said["day"]["mean"], 2))
