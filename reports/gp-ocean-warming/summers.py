"""How deep is the layer that the sun warms? Eleven summers, five means, and two judges on the wire.

pixi run dvc repro reports/gp-ocean-warming/dvc.yaml:summers
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    DEEP_LIGHT,
    DEPTHS,
    FADES,
    HERE,
    MODELS,
    NUMBERS,
    SUMMER,
    YEARS,
    as_depth,
    columns,
    evidence,
    fit,
    gls,
    kept,
    posterior,
    predict,
    quantiles,
    readings,
    record,
    seen_days,
    summers,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRIFTS = CONFIG["drifts"]  # °C by the end of August
LAGS = CONFIG["lags"]
BOTTOM = CONFIG["bottom"]  # m: the heat of the summer stays above


def judged(d, s):
    """What the thermometers on the wire say: the layer of every day, and where the heat of the summer went."""
    h = d["layer"][s]
    slopes, z = [], d["depth"]
    for column in d["water"][s].T:
        ok = np.isfinite(column)
        slopes.append(
            np.polyfit(d["heat"][s][ok], column[ok], 1)[0] if ok.sum() > 60 else np.nan
        )
    slopes = np.array(slopes)
    ok = np.isfinite(slopes)
    metres = np.arange(BOTTOM + 1.0)
    warmed = np.interp(metres, z[ok], slopes[ok])
    found = float(np.trapezoid(warmed, metres))  # of 1 K m that went in
    low, middle, high = np.nanquantile(h, [0.1, 0.5, 0.9])
    return dict(
        days=int(np.isfinite(h).sum()),
        low=float(low),
        middle=float(middle),
        high=float(high),
        mean_rate=float(1 / np.nanmean(1 / h)),
        found=found,
        spread=found / float(warmed[0]),
        profile=[
            round(float(v / warmed[0]), 3)
            for v in np.interp([1, 10, 20, 30, 45, 60, 80, 100], z[ok], slopes[ok])
        ],
    )


def by_change(d, lags=LAGS):
    """h from changes over k days only: the slope of ΔT on ΔH, with a constant for a loss that is always the same."""
    out = []
    for k in lags:
        top, bottom, each = 0.0, 0.0, []
        for y, heat in zip(d["y"], d["heat"], strict=True):
            a, b = heat[k:] - heat[:-k], y[k:] - y[:-k]
            ok = np.isfinite(b)
            a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
            top, bottom = top + a @ b, bottom + a @ a
            each.append(float((a @ a) / (a @ b)))
        out.append(dict(days=k, depth=float(bottom / top), each=each))
    return out


def orthogonal(d, s, theta):
    """The misfit may not look like the physics: K − K G (Gᵀ K G)⁻¹ Gᵀ K, with G the two columns of the trend."""
    ok = np.isfinite(d["y"][s])
    B, y, t = columns(d, s)[ok], d["y"][s][ok], d["t"][ok]
    noise = np.exp(2 * theta[2])
    K = readings(theta, t) - noise * np.eye(len(t))
    KG = K @ B
    beta, C = gls(
        y, B, K - KG @ np.linalg.solve(B.T @ KG, KG.T) + noise * np.eye(len(t))
    )
    return as_depth(beta[1], C[1, 1] ** 0.5)


def pieces(d, seen, theta, s):
    """The curve of one summer taken apart at the best h: physics, wind, and what the Gaussian process adds."""
    p = posterior(theta, d, seen, "heat, wind", s)
    h = quantiles(p)[1]
    ok = np.flatnonzero(seen[s])
    M = np.asarray(kept(d["heat"][s], d["light"][s], h)) / h
    A = readings(theta, d["t"][ok])
    B = np.stack([np.ones(len(ok)), -d["wind"][s][ok]], 1)
    beta, C = gls(d["y"][s][ok] - M[ok], B, A)
    f = (A - (np.exp(2 * theta[2]) + 1e-6) * np.eye(len(ok))) @ np.linalg.solve(
        A, d["y"][s][ok] - M[ok] - B @ beta
    )
    return dict(
        h=h,
        level=float(beta[0]),
        stir=float(beta[1]),
        stir_sd=float(C[1, 1] ** 0.5),
        misfit=np.interp(d["t"], d["t"][ok], f).round(3).tolist(),
        last=dict(heat=float(M[-1]), wind=float(-beta[1] * d["wind"][s][-1])),
    )


if __name__ == "__main__":
    d = summers(record())
    seen, n = seen_days(d), len(YEARS)
    jd = {k: jnp.asarray(np.nan_to_num(d[k])) for k in NUMBERS}
    out = dict(
        years=[
            dict(
                year=int(y),
                fog=int(d["fog"][s].sum()),
                known=int(seen[s].sum()),
                warmed=float(np.nanmean(d["y"][s][-3:]) - np.nanmean(d["y"][s][:3])),
                heat=float(d["heat"][s][-1]),
                wind=float(np.nanmean(d["wind_speed"][s])),
                judge=judged(d, s),
            )
            for s, y in enumerate(YEARS)
        ]
    )
    out["models"] = {}
    for name, (physics, windy, drift) in MODELS.items():
        theta, value = fit(d, seen, name)
        each = np.asarray(
            evidence(theta, jd, jnp.asarray(seen), physics, windy * 1.0, drift)
        )
        out["models"][name] = dict(
            theta=np.exp(theta).tolist(),
            evidence=value,
            each=each.tolist(),
            depths=[quantiles(posterior(theta, d, seen, name, s)) for s in range(n)]
            if physics
            else None,
        )
        print(
            name,
            np.exp(theta).round(3),
            round(value, 1),
            out["models"][name]["depths"],
            flush=True,
        )
    theta = np.log(out["models"]["heat"]["theta"])

    # the same trend with a flat prior, and a plain line
    trend = []
    for s in range(n):
        ok = seen[s]
        B, y, A = columns(d, s)[ok], d["y"][s][ok], readings(theta, d["t"][ok])
        beta, C = gls(y, B, A)
        plain, left = np.linalg.lstsq(B, y, rcond=None)[:2]
        P = np.linalg.inv(B.T @ B) * left[0] / (len(y) - 2)
        trend.append(
            dict(
                gls=as_depth(beta[1], C[1, 1] ** 0.5),
                plain=as_depth(plain[1], P[1, 1] ** 0.5),
                beta=beta.tolist(),
                cov=C.tolist(),
                plain_beta=plain.tolist(),
                plain_cov=P.tolist(),
                orthogonal=orthogonal(d, s, theta),
            )
        )
    out["trend"] = trend
    s = YEARS.index(2016)
    ok = seen[s]
    B, y, A = columns(d, s)[ok], d["y"][s][ok], readings(theta, d["t"][ok])
    limit = []
    for wide in (
        0.01,
        0.03,
        0.1,
        1.0,
        1e2,
        1e4,
        1e6,
        1e8,
    ):  # sd of the prior: °C for the level, 1/m for the slope
        row = dict(sd=wide)
        for kind in (np.float64, np.float32):
            V = (
                A
                + 1e4 * np.outer(B[:, 0], B[:, 0])
                + wide**2 * np.outer(B[:, 1], B[:, 1])
            ).astype(kind)
            row[kind.__name__] = float(
                wide**2
                * B[:, 1].astype(kind)
                @ np.linalg.solve(V, (y - y.mean()).astype(kind))
            )
        limit.append(row)
    out["limit"] = dict(rows=limit, flat=trend[s]["gls"][1], beta=trend[s]["beta"][1])

    # how wrong can the physics be? the settings are fitted again for each size
    out["drift"] = []
    for size in DRIFTS:
        for windy in (False, True):
            theta_s, value = fit(d, seen, (True, windy, size))
            out["drift"].append(
                dict(
                    size=size,
                    wind=windy,
                    theta=np.exp(theta_s).tolist(),
                    evidence=value,
                    depths=[
                        quantiles(posterior(theta_s, d, seen, (True, windy, size), k))
                        for k in range(n)
                    ],
                )
            )
            print("drift", size, windy, round(value, 1), flush=True)
    # is it really the wind of these days? the winds of other summers, and the same average wind for all
    out["swapped"] = [
        fit(d | dict(wind=np.roll(d["wind"], k, axis=0)), seen, "heat, wind")[1]
        for k in range(1, n)
    ]
    out["average_wind"] = fit(
        d | dict(wind=np.tile(d["wind"].mean(0), (n, 1))), seen, "heat, wind"
    )[1]
    out["changes"] = by_change(d)
    best = np.log(out["models"]["heat, wind"]["theta"])
    out["pieces"] = [pieces(d, seen, best, s) for s in range(n)]
    stir = np.array([p["stir"] for p in out["pieces"]])
    h = np.array([p["h"] for p in out["pieces"]])
    # the wind's work: ½ ρ g α h² dT/dt [W/m²] against ρ u*³ at 10 m/s
    lift = 0.5 * 1025 * 9.81 * 1.5e-4 * h**2 * stir / 86400
    out["energy"] = dict(
        lift=float(np.median(lift)),
        wind=float(1025 * (1.22 / 1025 * 1.3e-3 * 100) ** 1.5),
        share=(lift / (1025 * (1.22 / 1025 * 1.3e-3 * 100) ** 1.5)).tolist(),
    )
    out["light"] = dict(share=DEEP_LIGHT, fades=FADES)
    (HERE / "fits/summers.json").write_text(json.dumps(out, indent=1) + "\n")
    print([p["judge"] for p in out["years"]])
    print(trend, out["limit"], out["changes"], stir, out["energy"])
