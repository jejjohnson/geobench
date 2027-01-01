"""The numbers of tutorial 24.6: how wrong the wind of a weather model is, and what many
winds do for the answer."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from air import Footprints
from field import CONFIG as SQUARE, NOISE, Field
from make_field import read_plumes
from plumax.lagrangian import ensemble_inversion, transport_covariance
from scipy.stats import norm
from which import (
    CONFIG as WHICH,
    bands,
    footprint_matrix,
    inverted,
    ranked,
    read_cases,
    save,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SIGMAS = float(norm.ppf(0.5 + CONFIG["promise"] / 2))


def real_winds():
    """The angle between each real plume and the wind that came with it, by the speed of
    the wind: the middle of its box as seen from its origin, against the weather
    model."""
    rule, made = CONFIG["real"], []
    for r in read_plumes():
        if not r["plume_bounds"] or not r["wind_direction_avg_auto"]:
            continue
        west, south, east, north = json.loads(r["plume_bounds"])
        lon, lat = float(r["plume_longitude"]), float(r["plume_latitude"])
        x = ((west + east) / 2 - lon) * 111320 * np.cos(np.radians(lat))
        y = ((south + north) / 2 - lat) * 110900
        if np.hypot(x, y) < rule["far"]:
            continue
        # a wind from the north blows to the south
        to = float(r["wind_direction_avg_auto"]) + 180
        off = (np.degrees(np.arctan2(x, y)) - to + 180) % 360 - 180
        made.append([float(r["wind_speed_avg_auto"]), off])
    speed, off = np.array(made).T
    rows = []
    for low, high in zip(rule["speeds"], rule["speeds"][1:], strict=False):
        here = off[(speed >= low) & (speed < high)]
        rows.append(
            dict(
                speeds=[low, high],
                count=len(here),
                line=float(np.quantile(np.abs(here), rule["share"])),
                backwards=float(np.mean(np.abs(here) > 90)),
                middle=float(np.median(here)),
            )
        )
    return dict(speed=speed.tolist(), off=off.tolist(), rows=rows)


def draw_winds(rng, case, count):
    wrong = SQUARE["wind"]
    return (
        case["told_turn"] + np.radians(wrong["turn"]) * rng.normal(size=count),
        case["told_wind"] * np.exp(wrong["speed"] * rng.normal(size=count)),
    )


@jax.jit
def _solve_members(members, seen, expected):
    found = ensemble_inversion(
        members,
        seen,
        prior_mean=expected,
        prior_cov=jnp.eye(len(expected)) * WHICH["prior"]["spread"] ** 2,
        obs_variance=jnp.ones(len(seen)),
    )
    return found.mean, found.std


def with_members(members, seen, expected):
    """plumax's `ensemble_inversion`, in noises and kg/h."""
    mean, std = _solve_members(members / NOISE, seen.ravel() / NOISE, expected)
    return np.asarray(mean), np.asarray(std)


def judge(part, parts):
    """Each way on some of the pictures: the site it names, and the rate of the right
    site with its bar."""
    field, footprints = Field(), Footprints()
    rng = np.random.default_rng([CONFIG["seed"], part])
    out = []
    for case in read_cases("sites")[: CONFIG["pictures"]][part::parts]:
        site, rate = int(case["site"]), float(case["rate"])
        matrix = lambda a, u: footprint_matrix(
            field.sites, float(a), float(u), footprints, 2
        )
        turns, winds = draw_winds(rng, case, CONFIG["members"])
        members = np.stack([matrix(a, u) for a, u in zip(turns, winds, strict=True)])
        answers = dict(
            told=inverted(matrix(case["told_turn"], case["told_wind"]), case["seen"]),
            real=inverted(matrix(case["turn"], case["wind"]), case["seen"]),
        )
        expected = np.full(len(field.sites), WHICH["prior"]["rate"])
        answers["many"] = with_members(members, case["seen"], expected)
        # again, with the error of the wind at the leak that came out
        first = np.maximum(answers["many"][0], 0)
        answers["again"] = with_members(members, case["seen"], first)
        # the same gas if the plume were smooth, as all of these assume
        clean = matrix(case["turn"], case["wind"])[:, site] * rate
        smooth = clean + NOISE * rng.normal(size=clean.shape)
        answers["smooth"] = inverted(matrix(case["turn"], case["wind"]), smooth)
        answers["smooth_told"] = inverted(
            matrix(case["told_turn"], case["told_wind"]), smooth
        )
        answers["smooth_many"] = with_members(members, smooth, expected)
        again = np.maximum(answers["smooth_many"][0], 0)
        answers["smooth_again"] = with_members(members, smooth, again)
        one = dict(off=abs(float(np.degrees(case["told_turn"] - case["turn"]))))
        for name, (mean, std) in answers.items():
            mean, std = np.asarray(mean), np.asarray(std)
            one[name] = dict(
                right=bool(mean.argmax() == site),
                ratio=float(mean[site] / rate),
                held=bool(abs(mean[site] - rate) < SIGMAS * std[site]),
                bar=float(std[site]),
            )
        for name in ("places", "sure"):
            p = ranked(case, field, nobody=0.0, places=name)[1:]
            one[name] = dict(right=bool(p.argmax() == site), top=float(p.max()))
        out.append(one)
    return dict(part=part, of=dict(out=out))


if __name__ == "__main__":
    real = real_winds()
    made = [
        o
        for d in run_jobs(judge, [(k, 8) for k in range(8)], tasks_per_process=1)
        for o in d["of"]["out"]
    ]
    off = np.array([m["off"] for m in made])
    parts = bands(off)
    ways = {}
    for name in (k for k in made[0] if k != "off"):
        rows = [m[name] for m in made]
        right = np.array([r["right"] for r in rows])
        ways[name] = dict(
            right=float(right.mean()),
            by=[float(right[b].mean()) for b in parts],
        )
        if "held" in rows[0]:
            ways[name] |= dict(
                held=float(np.mean([r["held"] for r in rows])),
                ratio=np.quantile([r["ratio"] for r in rows], [0.1, 0.5, 0.9]).tolist(),
                bar=float(np.median([r["bar"] for r in rows])),
            )
        else:
            ways[name]["top"] = float(np.mean([r["top"] for r in rows]))
    # one pixel and all others, in the error that the winds make
    field, footprints = Field(), Footprints()
    case = read_cases("sites")[CONFIG["shown"]]
    rng = np.random.default_rng(CONFIG["seed"])
    turns, winds = draw_winds(rng, case, CONFIG["members"])
    own = field.sites[int(case["site"]) :][:1]
    members = np.stack(
        [
            footprint_matrix(own, a, u, footprints, 2)
            for a, u in zip(turns, winds, strict=True)
        ]
    )
    mean, error = transport_covariance(members, np.array([float(case["rate"])]))
    error = np.asarray(error)
    wrong = SQUARE["wind"]["turn"]
    near = norm.cdf(CONFIG["close"] / wrong) * 2 - 1
    draws = (
        rng.normal(size=(20000, 1)) * wrong,
        rng.normal(size=(20000, max(CONFIG["counts"]))) * wrong,
    )
    nearest = [
        float(np.mean(np.abs(draws[0] - draws[1][:, :n]).min(1) < CONFIG["close"]))
        for n in CONFIG["counts"]
    ]
    save(
        "winds",
        real=real,
        ways=ways,
        bands=[int(b.sum()) for b in parts],
        nearest=nearest,
        told_close=float(near),
        shown=dict(
            place=case["place"].tolist(),
            rate=float(case["rate"]),
            seen=case["seen"].tolist(),
            told=[float(case["told_turn"]), float(case["told_wind"])],
            turn=float(case["turn"]),
            turns=turns.tolist(),
            winds=winds.tolist(),
            mean=(np.asarray(mean)[:, 0] * case["rate"]).tolist(),
            std=np.sqrt(np.diag(error)).tolist(),
        ),
    )
    print(real["rows"])
    print(ways, [int(b.sum()) for b in parts], nearest, near)
