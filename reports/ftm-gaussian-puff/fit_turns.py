"""The numbers of tutorial 4.2 on a wind that turns: a spring of wind by the minute, and how
far the gas is from where a straight plume has it."""

import numpy as np
from puffs import HERE, quantiles, save, widths

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MINUTE = 60.0


def blowing(speed, way):
    """Eastward and northward wind from the direction that it comes from   [degrees]."""
    return -speed * np.sin(np.radians(way)), -speed * np.cos(np.radians(way))


def looks(speed, way):
    """For each look: where the gas of every minute before is   [m], and what wind a person
    would take, as the mean arrow of the last minutes."""
    u, v = blowing(speed, way)
    back = CONFIG["back"]
    now = np.arange(back, len(u), CONFIG["every"])
    before = now[:, None] - np.arange(back)  # the minute itself first
    u, v = u[before], v[before]
    calm = np.hypot(u[:, : CONFIG["mean"]].mean(1), v[:, : CONFIG["mean"]].mean(1)) < CONFIG["calm"]
    u, v, now = u[~calm], v[~calm], now[~calm]
    path = np.stack([np.cumsum(u, 1), np.cumsum(v, 1)]) * MINUTE
    arrows = {n: np.stack([u[:, :n].mean(1), v[:, :n].mean(1)]) for n in CONFIG["means"]}
    return now, path, arrows


def misses(path, arrows, at):
    """At the distance `at` from the leak: how far the gas lies beside a straight plume along
    each mean wind   [m]. Gas that hasn't come so far within the record is left out."""
    far = np.hypot(*path)
    there = far >= at
    got = there.any(1)
    k = there.argmax(1)
    pick = np.arange(len(k))
    last = np.maximum(k - 1, 0)
    a, b = far[pick, last], far[pick, k]
    share = np.where(k > 0, (at - a) / np.where(b > a, b - a, 1), at / b)
    start = np.where(k > 0, path[:, pick, last], 0)
    place = start + share * (path[:, pick, k] - start)
    off = {}
    for n, arrow in arrows.items():
        unit = arrow / np.hypot(*arrow)
        # beyond a quarter turn the gas is behind: it is as far off as it is from the leak
        aside = np.abs(unit[0] * place[1] - unit[1] * place[0])
        behind = (unit * place).sum(0) < 0
        off[n] = np.where(behind, at, aside)[got]
    return off, (k + 1)[got], got.mean()


def episode(speed, way, start):
    span = slice(start, start + CONFIG["long"] + 1)
    return dict(speed=speed[span], way=np.degrees(np.unwrap(np.radians(way[span]))))


if __name__ == "__main__":
    with np.load(HERE / "data/winds.npz") as file:
        when, speed, way = (file[k].astype(float) for k in ("when", "speed", "way"))
    now, path, arrows = looks(speed, way)
    out = dict(
        looks=len(now),
        share=len(now) / len(range(CONFIG["back"], len(speed), CONFIG["every"])),
        at={},
    )
    for at in CONFIG["at"]:
        off, minutes, got = misses(path, arrows, at)
        row = dict(age=quantiles(minutes), got=got, off={}, outside={})
        for n, v in off.items():
            row["off"][n] = quantiles(v)
            row["outside"][n] = {m: np.mean(v > 2 * widths(m, at)[0]) for m in CONFIG["letters"]}
        out["at"][str(int(at))] = row
        print(
            at,
            got.round(3),
            row["age"],
            {n: np.round(v).tolist() for n, v in row["off"].items()},
            {n: {m: round(float(q), 2) for m, q in v.items()} for n, v in row["outside"].items()},
        )
    # three hours for the figure: with a usual wind, the steadiest and the one that turns the most; and a calm one
    hours = np.arange(0, len(speed) - CONFIG["long"] - 1, CONFIG["long"])
    u, v = blowing(speed, way)
    block = lambda s: np.array([s[h : h + CONFIG["long"]] for h in hours])
    U, V, S = block(u), block(v), block(speed).mean(1)
    still = np.hypot(U.mean(1), V.mean(1)) / S
    half = CONFIG["long"] // 2
    first, second = (
        np.arctan2(V[:, s].mean(1), U[:, s].mean(1)) for s in (slice(0, half), slice(half, None))
    )
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (second - first)))))
    usual, slow = ((S > low) & (S < high) for low, high in CONFIG["hours"].values())
    halves = [np.hypot(U[:, a : a + half].mean(1), V[:, a : a + half].mean(1)) for a in (0, half)]
    smooth = np.mean(halves, 0) / S
    shown = dict(
        steady=hours[np.argmax(np.where(usual, still, -1))],
        turning=hours[
            np.argmin(np.where(usual, np.abs(turn - CONFIG["turn"]) / 90 + 1 - smooth, 9))
        ],
        calm=hours[np.argmin(np.where(slow, still, 9))],
    )
    out["episodes"] = {k: dict(when=when[h], **episode(speed, way, h)) for k, h in shown.items()}
    for k, h in shown.items():
        print(
            k,
            np.datetime64(int(when[h]), "s"),
            S[h // CONFIG["long"]].round(1),
            turn[h // CONFIG["long"]].round(),
            still[h // CONFIG["long"]].round(2),
        )
    save("turns", out)
