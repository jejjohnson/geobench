"""One look inside: where the network puts the profiles, what it does to distances, two maps, and water that no fit has seen.

pixi run dvc repro reports/gp-two-currents/dvc.yaml:look
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jobs import spread
from model import (
    FEW,
    HERE,
    KNOWN_NOISE,
    ROUNDS,
    Units,
    draw,
    fit,
    inputs,
    predict,
    profiles,
    score,
    seen_through,
    start,
    summary,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


N, SEED, KEEP = CONFIG["n"], CONFIG["seed"], CONFIG["keep"]  # the running example
SHOWN = CONFIG["shown"]  # rounds of the picture
HIDDEN_SHOWN, PAIRS = CONFIG["hidden_shown"], CONFIG["pairs"]
MAPS, STEP = (
    CONFIG["maps"],
    CONFIG["step"],
)  # which of the saved days, and every which cell (0.25°)
WARM, AWAY, AWAY_SEEDS = (
    CONFIG["warm"],
    CONFIG["away"],
    CONFIG["away_seeds"],
)  # m of sea level: the fits of `away` only get profiles below it


def load():
    d = profiles()
    units = Units(d)
    return d, units, units.x(d["raw"]), units.y(d["celsius"])


def trained(kind, x, y, seed=CONFIG["seed_trained"], c=0.0, noise=None, keep=1):
    plain = (
        fit(start("plain"), "plain", x, y, rounds=FEW)[0] if kind == "held" else None
    )
    p, _, path = fit(
        first := start(kind, seed, plain),
        kind,
        x,
        y,
        c,
        noise,
        ROUNDS if kind in ("free", "held") else FEW,
        keep,
    )
    return p, jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), first, path)


def next_to(z, celsius, new, of_new):
    """How far the temperature of the nearest reading in z is off, for the readings themselves (without the reading) and for hidden ones, °C."""
    apart = lambda a: np.linalg.norm(
        np.asarray(a)[:, None] - np.asarray(z)[None], axis=-1
    )
    own = apart(z) + np.diag(np.full(len(z), np.inf))
    return [
        float(np.median(np.abs(celsius[own.argmin(1)] - celsius))),
        float(np.median(np.abs(celsius[apart(new).argmin(1)] - of_new))),
    ]


def inside():
    d, units, x, y = load()
    i, hidden = (
        draw(d, N, SEED),
        np.random.default_rng(CONFIG["seed_inside"]).permutation(
            np.flatnonzero(d["hidden"])
        )[:HIDDEN_SHOWN],
    )
    p, path = trained("free", x[i], y[i], SEED, keep=KEEP)
    frames = []
    for r in SHOWN:
        q = jax.tree.map(lambda a, k=r * KEEP // ROUNDS: a[k], path)
        z = seen_through("free", q, x[i])
        said = predict(q, "free", x[i], y[i], x[d["hidden"]])
        frames.append(
            dict(
                round=r,
                train=np.asarray(z).tolist(),
                hidden=np.asarray(seen_through("free", q, x[hidden])).tolist(),
                neighbour=next_to(
                    z,
                    d["celsius"][i],
                    seen_through("free", q, x[d["hidden"]]),
                    d["celsius"][d["hidden"]],
                ),
                score=score(*said, y[d["hidden"]], units.sd),
                **summary(q, "free", x[i], y[i], units.sd),
            )
        )
    plain, _ = trained("plain", x[i], y[i])
    at = lambda rows: [
        dict(
            level=float(d["level"][k]),
            lat=float(d["lat"][k]),
            lon=float(d["lon"][k]),
            celsius=float(d["celsius"][k]),
        )
        for k in rows
    ]
    out = dict(
        train=at(i),
        hidden=at(hidden),
        frames=frames,
        plain=dict(
            neighbour=next_to(
                seen_through("plain", plain, x[i]),
                d["celsius"][i],
                seen_through("plain", plain, x[d["hidden"]]),
                d["celsius"][d["hidden"]],
            ),
            score=score(
                *predict(plain, "plain", x[i], y[i], x[d["hidden"]]),
                y[d["hidden"]],
                units.sd,
            ),
            **summary(plain, "plain", x[i], y[i], units.sd),
        ),
    )
    # pairs of hidden profiles: how far apart they are for the plain stretch and for a network
    rng = np.random.default_rng(CONFIG["seed_inside_2"])
    a, b = (rng.permutation(np.flatnonzero(d["hidden"]))[:PAIRS] for _ in range(2))
    apart = lambda kind, q, c=0.0: np.linalg.norm(
        np.asarray(seen_through(kind, q, x[a], c) - seen_through(kind, q, x[b], c)),
        axis=1,
    )
    before = apart("plain", plain)
    out["pairs"] = dict(plain=before.tolist(), free=apart("free", p).tolist())
    for c in (0.1, 0.5):
        q, _ = trained("held", x[i], y[i], SEED, c)
        stretched = np.linalg.norm(
            np.asarray((x[a] - x[b]) * np.exp(q["stretch"])), axis=1
        )  # its own first step
        after = apart("held", q, c)
        assert ((1 - c) ** 3 * stretched - 1e-9 <= after).all() and (
            after <= (1 + c) ** 3 * stretched + 1e-9
        ).all()
        out["pairs"][f"held {c}"] = dict(
            before=stretched.tolist(), after=after.tolist()
        )
    return out


def maps():
    d, units, x, y = load()
    i, m = draw(d, N, SEED), np.load(HERE / "data/maps.npz")
    lon, lat = np.meshgrid(m["lon"][::STEP], m["lat"][::STEP])
    out = dict(
        lon=lon[0].tolist(),
        lat=lat[:, 0].tolist(),
        days=[int(m["day"][k]) for k in MAPS],
        floor=np.round(m["floor"][::STEP, ::STEP]).tolist(),
        level=[
            np.nan_to_num(m["level"][k][::STEP, ::STEP], nan=-9).tolist() for k in MAPS
        ],
    )
    for name, kind, seed, c in (
        ("plain", "plain", 0, 0.0),
        ("held", "held", 0, 0.1),
        ("free 1", "free", 0, 0.0),
        ("free 2", "free", 1, 0.0),
    ):
        p, _ = trained(kind, x[i], y[i], seed, c)
        said = []
        for k in MAPS:
            new = units.x(
                inputs(
                    lon,
                    lat,
                    np.nan_to_num(m["level"][k][::STEP, ::STEP]),
                    m["floor"][::STEP, ::STEP],
                    float(m["day"][k]),
                ).reshape(-1, 7)
            )
            mean, variance = predict(p, kind, x[i], y[i], new, c)
            said.append(
                dict(
                    mean=(units.mean + units.sd * np.asarray(mean)).tolist(),
                    sd=(units.sd * np.sqrt(np.asarray(variance))).tolist(),
                )
            )
        out[name] = said
    return out


def away(task):
    """Fits that only know water with a sea level below `WARM`, scored on hidden floats on both sides of it."""
    seed, kind, c, known = task
    d, units, x, y = load()
    i, noise = (
        draw(d, AWAY, seed, d["level"] < WARM),
        KNOWN_NOISE / units.sd if known else None,
    )
    p, _ = trained(kind, x[i], y[i], seed, c, noise)
    row = dict(seed=seed, kind=kind, c=c, known=known)
    for name, side in (("cold", d["level"] < WARM), ("warm", d["level"] >= WARM)):
        at = d["hidden"] & side
        row[name] = score(
            *predict(p, kind, x[i], y[i], x[at], c, noise), y[at], units.sd
        )
    return row


if __name__ == "__main__":
    tasks = [
        (s, *kind)
        for kind in (
            ("held", 0.1, False),
            ("held", 0.5, False),
            ("held", 0.5, True),
            ("free", 0.0, False),
            ("free", 0.0, True),
            ("plain", 0.0, False),
            ("picked", 0.0, False),
        )
        for s in range(AWAY_SEEDS)
    ]
    out = dict(away=spread(away, tasks), inside=inside(), maps=maps())
    (HERE / "fits/look.json").write_text(json.dumps(out) + "\n")
