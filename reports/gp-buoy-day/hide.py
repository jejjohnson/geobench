"""The second half of 2023 with two readings a day, as a satellite would give them, against what the buoy measured.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:hide

Writes `fits/hidden.csv` (one row a method), `fits/days.csv` (one row a day) and `fits/hidden.npz` (the curves).
"""

import json

import jax
import numpy as np
import pandas as pd
import scipy.linalg as sl
from model import (
    DAY,
    HALF,
    HERE,
    SATELLITE,
    STEP,
    SUNRISE,
    WARMEST,
    both_ways,
    forward,
    looks,
    meant,
    read,
    sea,
    solar_steps,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HOUR = 7  # readings in the mean around one time
WAYS = CONFIG["ways"]  # fmt: skip


def smooth(values, width=HOUR):
    return (
        pd.Series(values).rolling(width, center=True, min_periods=5).mean().to_numpy()
    )


def spread_of_change(theta, model, y, seen, H, early, late):
    """Error bar of f(late) - f(early) given all readings, from the gains of the way back."""
    notes, A = forward(theta, model, y, seen)
    _, S = both_ways(theta, model, y, seen)
    filtered, predicted, S, A = (
        np.asarray(v) for v in (notes.filtered_covs, notes.predicted_covs, S, A)
    )
    out = []
    for a, b in zip(early, late, strict=True):
        # Cov(z_a, z_b | y) = G_a … G_{b-1} S_b, with G_k = P_k Aᵀ (P_{k+1}⁻)⁻¹
        gains = np.linalg.solve(predicted[a + 1 : b + 1], A @ filtered[a:b])
        row = H.copy()
        for gain in gains:
            row = gain @ row
        out.append(H @ S[a] @ H + H @ S[b] @ H - 2 * row @ S[b] @ H)
    return np.sqrt(np.maximum(out, 0))


def curve(theta, model, carry, water, half):
    """Mean and error bar of the water in the second half, and of its two changes."""
    steps = np.arange(len(water))
    seen = np.isfinite(water) & (((steps < half) & carry) | looks(steps))
    first = 0 if carry else half
    y, seen = water[first:], seen[first:]
    level = y[seen].mean()
    m, S = jax.jit(lambda y, seen: both_ways(theta, model, y, seen))(y - level, seen)
    H = np.asarray(sea(theta, model).sde_params().H[0])
    mean = np.asarray(m) @ H + level
    bar = np.sqrt(np.einsum("d, kde, e -> k", H, np.asarray(S), H))
    changes = [
        spread_of_change(theta, model, y - level, seen, H, a - first, b - first)
        for a, b in times(half)
    ]
    return mean[half - first :], bar[half - first :], changes


def times(half):
    """The steps at 06:30 and 13:30, and at 06:30 and 16:30, of every solar day in the second half."""
    early = solar_steps(SUNRISE)
    pairs = [
        (early[: len(solar_steps(h))], solar_steps(h)) for h in (SATELLITE, WARMEST)
    ]
    return [(a[a >= half], b[a >= half]) for a, b in pairs]


def dense(theta, water, half):
    """The kernels that we mean, without any cut, from the readings of the second half only."""
    steps = np.arange(half, len(water))
    at = steps[looks(steps) & np.isfinite(water[half:])]
    level = water[at].mean()
    low = np.linalg.cholesky(
        meant(theta, (at[:, None] - at) * STEP) + theta["noise"] ** 2 * np.eye(len(at))
    )
    cross = meant(theta, (steps[:, None] - at) * STEP)
    inner = sl.solve_triangular(low, cross.T, lower=True)
    prior = meant(theta, np.zeros(1))[0]
    bars = [
        np.sqrt(
            2 * (prior - meant(theta, (b - a) * STEP))
            - ((inner[:, b - half] - inner[:, a - half]) ** 2).sum(0)
        )
        for a, b in times(half)
    ]
    return (
        cross @ sl.cho_solve((low, True), water[at] - level) + level,
        np.sqrt(prior - (inner**2).sum(0)),
        bars,
    )


def simple(water, half):
    """A straight line between the looks, and the mean day of the first half on top of one."""
    steps = np.arange(len(water))
    at = steps[(steps >= half) & looks(steps) & np.isfinite(water)]
    before = (
        water[:half]
        - pd.Series(water[:half])
        .rolling(DAY + 1, center=True, min_periods=100)
        .mean()
        .to_numpy()
    )
    shape = np.array([np.nanmean(before[phase::DAY]) for phase in range(DAY)])
    shape = np.tile(smooth(np.tile(shape, 3))[DAY : 2 * DAY], 365)
    line = np.interp(steps, at, water[at])[half:]
    return dict(
        line=line,
        mean_day=shape[half:] + np.interp(steps, at, water[at] - shape[at])[half:],
    )


if __name__ == "__main__":
    table = read()
    water, half = table["water"].to_numpy(), int((table.index < HALF).sum())
    fits = json.loads((HERE / "fits/settings.json").read_text(encoding="utf-8"))
    curves = {
        name: (mean, None, [None, None]) for name, mean in simple(water, half).items()
    }
    curves |= {
        name: curve(fits[model]["theta"], model, carry, water, half)
        for name, (model, carry) in WAYS.items()
    }
    curves["dense"] = dense(fits["page"]["theta"], water, half)

    steps = np.arange(half, len(water))
    hidden = np.isfinite(water[half:]) & ~looks(steps)
    around = smooth(water)
    wind = table["wind"].to_numpy()
    rows, days = [], pd.DataFrame(index=table.index[times(half)[0][0]].date)
    days["wind"] = [np.nanmean(wind[a : a + 60]) for a in times(half)[0][0]]
    for name, (mean, bar, changes) in curves.items():
        model = WAYS.get(name, ("page",))[0]
        miss = (water[half:] - mean)[hidden]
        row = dict(
            way=name,
            state=sea(fits[model]["theta"], model).state_dim if name in WAYS else None,
            hidden_c=np.sqrt(np.mean(miss**2)),
        )
        if bar is not None:
            row["hidden_inside"] = np.mean(
                np.abs(miss)
                < 1.96 * np.hypot(bar, fits[model]["theta"]["noise"])[hidden]
            )
        for label, (a, b), spread in zip(
            ("to_1330", "to_1630"), times(half), changes, strict=True
        ):
            truth, guess = around[b] - around[a], mean[b - half] - mean[a - half]
            good = np.isfinite(truth)
            row[f"{label}_c"] = np.sqrt(np.mean((truth - guess)[good] ** 2))
            row[f"{label}_bias_c"] = np.mean((guess - truth)[good])
            if spread is not None:
                row[f"{label}_inside"] = np.mean(
                    np.abs(truth - guess)[good] < 1.96 * spread[good]
                )
                row[f"{label}_bar_c"] = 1.96 * spread.mean()
            days.loc[days.index[: len(truth)], f"{label}_truth"] = truth
            days.loc[days.index[: len(truth)], f"{label}_{name}"] = guess
        rows.append(row)
    out = pd.DataFrame(rows).set_index("way")
    out.round(4).to_csv(HERE / "fits/hidden.csv")
    days.round(4).to_csv(HERE / "fits/days.csv", index_label="day")
    np.savez_compressed(
        HERE / "fits/hidden.npz",
        **{name: mean.astype("f4") for name, (mean, _, _) in curves.items()},
        page_bar=curves["page"][1].astype("f4"),
    )
    print(out.round(3).to_string())
    print(
        "largest gap between dense and alone:",
        np.abs(curves["dense"][0] - curves["alone"][0]).max(),
        "°C",
    )
    print(
        "mean",
        days.filter(like="truth").mean().round(3).to_dict(),
        "spread",
        days.filter(like="truth").std().round(3).to_dict(),
    )
