"""The lane in 64 samples, and the error bars on the hidden days. Seconds.

    python reports/gp-ship-lane/judge.py

Writes `fits/answers.json`: for both models, the middle, the width and the strength of the lane at 23 longitudes with
the range of 95 % of the samples, and how many squares of the hidden days fall into their 95 % range.
"""

import json

import model
import numpy as np
import solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LON, NORTH = np.arange(*CONFIG["lon"]) + CONFIG["west"], np.arange(*CONFIG["north"])
WHAT = ("middle", "width", "strength", "north", "south")


def lane(f):
    """Of sections from south to north, (..., 221): the place of the highest value (km), the width of the part around it
    that is higher than half way to the air beside the lane, how much higher the lane is than that air, and how far the
    part goes to the north and to the south. The air beside the lane is the mean of the lowest value on each side."""
    top = f.argmax(-1)
    peak = np.take_along_axis(f, top[..., None], -1)[..., 0]
    k = np.arange(f.shape[-1])
    north, south = k >= top[..., None], k <= top[..., None]
    beside = (
        np.where(north, f, np.inf).min(-1) + np.where(south, f, np.inf).min(-1)
    ) / 2
    low = f < ((peak + beside) / 2)[..., None]
    # the first place below half way on each side, or the edge of the box
    up = np.where(low & north, k, len(k)).min(-1)
    down = np.where(low & south, k, -1).max(-1)
    return dict(
        zip(
            WHAT,
            (
                NORTH[top],
                2.0 * (up - down - 1),
                peak - beside,
                2.0 * (up - top),
                2.0 * (top - down),
            ),
            strict=True,
        )
    )


def share_of_a_square(reach):
    """The variance of the mean of a day's field over a square, if the field itself has 1."""
    at = np.random.default_rng(CONFIG["seed"]).random((2, 200_000, 2)) * solve.SQUARE
    return float(np.mean(model.matern(np.linalg.norm(at[0] - at[1], axis=1), reach)))


if __name__ == "__main__":
    seen, hidden, mean = model.load()
    _, truth, count, day = solve.hidden_squares(hidden)
    out = {}
    for which in model.SETTINGS:
        theta = solve.settings(which)
        run = np.load(solve.FITS / f"lane_{which}.npz")
        best, samples = run["best"], run["samples"]
        cuts = slice(2400, 2400 + len(LON) * len(NORTH))
        one = lane(best[cuts].reshape(len(LON), -1))
        many = lane(samples[:, cuts].reshape(len(samples), len(LON), -1))
        sides = {
            name: dict(best=one[name].tolist(), low=np.quantile(many[name], 0.025, 0).tolist(), high=np.quantile(many[name], 0.975, 0).tolist())
            for name in WHAT
        }  # fmt: skip
        error = truth - best[cuts.stop :]
        variance = samples[:, cuts.stop :].var(0, ddof=1) + theta["noise"] ** 2 / count
        if "day_size" in theta:
            variance = variance + theta["day_size"] ** 2 * share_of_a_square(
                theta["day_reach"]
            )
        squares = dict(
            count=len(truth),
            inside=float(np.mean(np.abs(error) < 1.96 * np.sqrt(variance))),
            error=float(np.sqrt(np.mean(error**2))),
            expected=float(np.sqrt(variance.mean())),
            by_day={int(d): float(error[day == d].mean()) for d in np.unique(day)},
        )
        out[which] = dict(
            lane=sides,
            hidden=squares,
            bar=float(samples[:, :2400].std(0, ddof=1).mean()),
            seconds=float(run["seconds"]),
        )
        at = list(LON).index(87)
        print(
            which,
            {
                k: [round(v[q][at], 1) for q in ("best", "low", "high")]
                for k, v in sides.items()
            },
            squares,
            out[which]["bar"],
        )
    (solve.FITS / "answers.json").write_text(json.dumps(out, indent=1) + "\n")
