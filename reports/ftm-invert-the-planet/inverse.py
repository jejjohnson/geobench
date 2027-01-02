"""The small linear problem that the long runs leave: measurements, responses, beliefs
and their closed answer. Pages 33.1 and 33.3 to 33.6 share it."""

from dataclasses import dataclass, replace

import numpy as np
from beliefs import CONFIG as BELIEFS, of_regions, tents
from eyes import means
from world import HERE, ROWS, prior, unknowns


@dataclass
class Problem:
    """`y = h @ q + error`, with `q` the departures from the maps.

    `q` holds `unknowns()` times twelve months [Tg], then the corrections of the first
    air (in tens of ppb) and the offsets of the satellite (ppb); `b` is their prior
    covariance and `r` the variance of each measurement."""

    y: np.ndarray
    h: np.ndarray
    r: np.ndarray
    b: np.ndarray
    lat: np.ndarray
    month: np.ndarray
    sat: np.ndarray  # is it the satellite?
    site: np.ndarray  # the box of the satellite or the station

    def take(self, keep):
        """Some of the measurements."""
        cut = {k: getattr(self, k)[keep] for k in ("y", "h", "r", "lat", "month")}
        return replace(self, **cut, sat=self.sat[keep], site=self.site[keep])


def responses():
    """The long runs put together: `sources` (unknown x month, measurement) for a Tg,
    and the other runs by name."""
    files = [np.load(HERE / f"fits/responses_{m}.npz") for m in range(12)]
    rest = np.load(HERE / "fits/responses_others.npz")
    out = {}
    for k in ("sat", "low", "flasks", "column", "burden"):
        by_month = np.stack([f[k] for f in files], 1)  # (unknown, month, ...)
        out[k] = by_month.reshape(-1, *by_month.shape[2:])
        out["others_" + k] = rest[k]
    out["names"], out["keys"] = list(rest["names"]), rest["keys"]
    return out


def problem(runs, product="blended", sees="low", offsets=True):
    """Everything that was measured in 2019, less what the maps say."""
    e = np.load(HERE / "fits/eyes.npz")
    fixed = e["sat_fixed_low" if sees == "low" else "sat_fixed"]
    _, _, said = means(e["sat_day"], e["sat_box"], e[f"sat_{product}"] - fixed)
    keys = runs["keys"]
    lat, month, box = ROWS[(keys % 3312) // 72], keys // 3312, keys % 3312
    near = np.abs(lat) <= BELIEFS["within"]
    starts = [n for n, name in enumerate(runs["names"]) if name.startswith("start")]
    side = lambda a, b: np.concatenate([a, b], 0)
    sat = side(runs[sees], runs[f"others_{sees}"][starts])[:, near]
    ground = side(runs["flasks"], runs["others_flasks"][starts])
    belts = tents(lat[near]).T
    h = np.block([[sat, ground], [belts, np.zeros((len(belts), ground.shape[1]))]]).T
    y = np.concatenate(
        [
            said[near] - runs[f"others_{sees}"][0][near],
            e["flask_value"] - runs["others_flasks"][0],
        ]
    )
    sources = of_regions()
    some = np.concatenate(
        [
            np.full(len(starts), BELIEFS["start"] ** 2),
            np.full(len(belts), BELIEFS["offset"] ** 2 if offsets else 1e-12),
        ]
    )
    b = np.zeros((len(sources) + len(some),) * 2)
    b[: len(sources), : len(sources)] = sources
    b[range(len(sources), len(b)), range(len(sources), len(b))] = some
    return Problem(
        y=y,
        h=h.astype(float),
        r=np.ones(len(y)),
        b=b,
        lat=np.concatenate([lat[near], e["flask_lat"]]),
        month=np.concatenate([month[near], e["flask_month"]]),
        sat=np.arange(len(y)) < near.sum(),
        site=np.concatenate([box[near].astype(str), e["flask_site"]]),
    )


def seen(runs, p):
    """Which of all readings are in the problem."""
    rows = runs["keys"] % 3312 // 72
    sat = np.isin(rows, np.unique(p.site[p.sat].astype(int) // 72))
    flasks = np.isin(np.load(HERE / "fits/eyes.npz")["flask_site"], p.site[~p.sat])
    return np.concatenate([sat, flasks])


def invert(p):
    """The closed answer: the departures, their covariance, and the gain's two parts."""
    weighted = p.h.T / p.r
    precise = weighted @ p.h + np.linalg.inv(p.b)
    cov = np.linalg.inv(precise)
    cov = (cov + cov.T) / 2
    return cov @ (weighted @ p.y), cov


def yearly(p):
    """Sums over the months   (source, unknown)."""
    size = len(unknowns())
    return np.hstack(
        [np.kron(np.eye(size), np.ones(12)), np.zeros((size, p.h.shape[1] - size * 12))]
    )


def ends(p):
    """Where the sources and the offsets sit among the unknowns."""
    size, belts = len(unknowns()) * 12, len(BELIEFS["belts"])
    return slice(0, size), slice(p.h.shape[1] - belts, p.h.shape[1])


__all__ = [
    "BELIEFS",
    "Problem",
    "ends",
    "invert",
    "prior",
    "problem",
    "responses",
    "seen",
    "unknowns",
    "yearly",
]
