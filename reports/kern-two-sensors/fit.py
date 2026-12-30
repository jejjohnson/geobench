"""The numbers of the page on several outputs. About two minutes on four cores."""

import json
import time

import numpy as np
from sensors import HERE, NITRATE, as_inputs, cruise, settings, straight, together

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HIDDEN, SPLITS = CONFIG["hidden"], CONFIG["splits"]
STATIONS = CONFIG["stations"]  # where the nitrate was measured
NOISES = CONFIG["noises"]  # added to the nitrate, µmol/kg
SHOWN = CONFIG["shown"]  # stations with nitrate, in the figure with the profiles


def rms(v):
    return float(np.sqrt(np.mean(np.concatenate(v) ** 2)))


if __name__ == "__main__":
    began = time.perf_counter()
    X0, Y0, S0 = cruise(2015)
    mean, spread = Y0.mean(0), Y0.std(0)
    # the settings come from the cruise of 2015, from every third station
    q = np.isin(
        S0, np.random.default_rng(CONFIG["seed"]).permutation(S0.max() + 1)[:22]
    )
    Z0 = (Y0[q] - mean) / spread
    joint, evidence = settings(X0[q], Z0, 60)
    own, own_evidence = settings(X0[q], Z0[:, [NITRATE]], 60)
    print(
        "settings",
        [np.round(v, 3).tolist() for v in joint],
        [np.round(v, 3).tolist() for v in own],
        evidence,
        own_evidence,
        time.perf_counter() - began,
        flush=True,
    )
    raw = np.corrcoef(Z0.T)
    careless = (
        joint[0],
        raw,
        joint[2],
    )  # the plain correlations of the bottles of all depths

    X, Y, S = cruise(2012)
    Z, every, none = (Y - mean) / spread, np.ones(len(X), bool), np.zeros(len(X), bool)
    off, noisy, cleaned, shown = {}, {}, {}, {}
    for split in range(SPLITS):
        rng = np.random.default_rng(split)
        order = rng.permutation(S.max() + 1)
        hidden, rest = np.isin(S, order[:HIDDEN]), order[HIDDEN:]
        for many in STATIONS:
            seen = np.isin(S, rest[:many])
            guess = {
                "own": together(X, Z[:, [NITRATE]], [seen], hidden, 0, own),
                "alone": together(X, Z, [none, none, seen], hidden, NITRATE, joint),
                "same": together(X, Z, [seen, seen, seen], hidden, NITRATE, joint),
                "more": together(
                    X, Z, [~hidden, ~hidden, seen], hidden, NITRATE, joint
                ),
                "there": together(X, Z, [every, every, seen], hidden, NITRATE, joint),
                "careless": together(
                    X, Z, [every, every, seen], hidden, NITRATE, careless
                ),
                "straight": straight(Z, seen, hidden),
                "inputs": as_inputs(X, Z, seen, hidden),
            }
            for k, f in guess.items():
                off.setdefault(k, {}).setdefault(many, []).append(
                    (f - Z[hidden, NITRATE]) * spread[NITRATE]
                )
            if split == 0 and many == SHOWN:
                shown = dict(
                    guess={
                        k: (v * spread[NITRATE] + mean[NITRATE]).round(2).tolist()
                        for k, v in guess.items()
                    },
                    truth=Y[hidden, NITRATE].round(2).tolist(),
                    station=S[hidden].tolist(),
                    depth=(10 * (2 ** (X[hidden, 2] / 20) - 1)).round(1).tolist(),
                    seen=sorted(int(s) for s in rest[:many]),
                )
        # the same places again, but with a worse sensor for the nitrate
        seen = np.isin(S, rest[:24])
        extra = rng.normal(size=len(Z))
        for e in NOISES:
            W, noise = Z.copy(), joint[2].copy()
            W[:, NITRATE] += e / spread[NITRATE] * extra
            noise[NITRATE] += (e / spread[NITRATE]) ** 2
            for k, w in (("alone", [none, none, seen]), ("same", [seen] * 3)):
                f = together(X, W, w, hidden, NITRATE, (*joint[:2], noise))
                noisy.setdefault(k, {}).setdefault(e, []).append(
                    (f - Z[hidden, NITRATE]) * spread[NITRATE]
                )
                f = together(
                    X, W, w, seen, NITRATE, (*joint[:2], noise)
                )  # at the measured bottles
                cleaned.setdefault(k, {}).setdefault(e, []).append(
                    (f - Z[seen, NITRATE]) * spread[NITRATE]
                )
        print(split, {k: round(rms(v[SHOWN]), 2) for k, v in off.items()}, flush=True)
    wins = {
        f"{a} beats {b}": {
            m: sum(
                rms([p]) < rms([q]) for p, q in zip(off[a][m], off[b][m], strict=True)
            )
            for m in STATIONS
        }
        for a, b in (
            ("more", "alone"),
            ("there", "alone"),
            ("inputs", "there"),
            ("straight", "there"),
            ("same", "alone"),
            ("more", "own"),
        )
    }
    pack = lambda s: dict(
        lengths=np.ravel(s[0]).tolist(),
        between=np.asarray(s[1]).tolist(),
        noise=np.ravel(s[2]).tolist(),
    )
    B = joint[1]
    # how temperature, salinity and nitrate belong together within one layer, in 2015
    depth = 10 * (2 ** (X0[:, 2] / 20) - 1)
    layers = {
        f"{a} to {b} m": (depth >= a) & (depth < b)
        for a, b in ((0, 30), (60, 120), (180, 320), (320, 501))
    }
    by_depth = {
        k: dict(
            zip(
                ("temperature-salinity", "temperature-nitrate", "salinity-nitrate"),
                np.corrcoef(Y0[w].T)[[0, 0, 1], [1, 2, 2]].tolist(),
                strict=True,
            )
        )
        for k, w in layers.items()
    }
    said = dict(
        bottles=dict(learn=int(q.sum()), test=len(X)),
        stations=dict(learn=22, test=int(S.max() + 1)),
        mean=mean.tolist(),
        spread=spread.tolist(),
        varies=float(Y[:, NITRATE].std()),
        joint=pack(joint),
        own=pack(own),
        likeness=(B / np.sqrt(np.outer(np.diag(B), np.diag(B)))).tolist(),
        explained=dict(
            both=float(B[2, :2] @ np.linalg.solve(B[:2, :2], B[2, :2]) / B[2, 2]),
            temperature=float(B[2, 0] ** 2 / B[0, 0] / B[2, 2]),
            salinity=float(B[2, 1] ** 2 / B[1, 1] / B[2, 2]),
        ),
        raw=raw.tolist(),
        errors={k: {m: rms(e) for m, e in v.items()} for k, v in off.items()},
        noisy={k: {m: rms(e) for m, e in v.items()} for k, v in noisy.items()},
        cleaned={k: {m: rms(e) for m, e in v.items()} for k, v in cleaned.items()},
        by_depth=by_depth,
        wins=wins,
        largest_change=float(
            max(
                np.abs(a - b).max()
                for a, b in zip(
                    sum(off["same"].values(), []),
                    sum(off["alone"].values(), []),
                    strict=True,
                )
            )
        ),
        shown=shown,
        seconds=time.perf_counter() - began,
    )
    (HERE / "fits/share.json").write_text(json.dumps(said) + "\n")
    print({k: v for k, v in said.items() if k != "shown"})
