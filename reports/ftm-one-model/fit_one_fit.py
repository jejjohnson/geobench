"""The numbers of tutorial 21.1: a plume fitted to the light itself, beside the same
plume fitted to a map of gas. Writes `fits/one_fit.json`."""

import json

import jax.numpy as jnp
import numpy as np
from balance import MADE, spread
from inversion import CONFIG as PLUME
from scipy.optimize import minimize_scalar
from sky import (
    HERE,
    LEAK,
    REPORTS,
    SHAPE,
    WAYS,
    Sky,
    fit_ways,
    misfit,
    parts,
    save,
    smooth,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STATION = CONFIG["station"]
HOUR = 3600
SIZE = MADE["size"]


def of_rate(rate):
    """The z of the smooth leak of the station, for a rate in kg/h."""
    middle, width = PLUME["rate"]
    line = rate / HOUR / STATION["wind"]
    return jnp.array([np.log(line / middle) / width, *STATION["z"]])


def far_off(x, light, seen, gas, way):
    """The squared leftover if a leak is e^x times what we think."""
    return float(jnp.sum(misfit(light, seen, np.exp(x) * gas, way)[0] ** 2))


def handovers(sky):
    """What each way makes of a smooth plume without noise whose shape it knows, over
    the truth, by the side of a pixel and the size of the leak."""
    out = []
    for size in CONFIG["pixels"]:
        fine = round(size / CONFIG["finest"])
        light = sky.light_of(sky.kept, fine)
        shape = np.ceil(np.array(SHAPE) * SIZE / size).astype(int)  # the same ground
        leak = np.array(LEAK) * SIZE / size
        edges = {n: parts(shape, leak, size, fine=n) for n in (1, fine)}
        rows = {way: [] for way in WAYS}
        for rate in CONFIG["sizes"]:
            seen = light.spectra(smooth(of_rate(rate), edges[fine])) @ light.basis
            for way in WAYS:
                gas = smooth(of_rate(rate), edges[fine if way == "one" else 1])
                found = minimize_scalar(
                    far_off,
                    bounds=(-2, 1),
                    args=(light, seen, gas, way),
                    method="bounded",
                )
                rows[way].append(float(np.exp(found.x)))
        out.append(dict(size=size, **rows))
    return out


def leftovers(sky, seen, piece, z):
    """What a fit of the light leaves in the pixels of the plume. The part of a pixel's
    squared leftover that has the shape of a bit more methane and the rest, both less
    what the ground alone has, and the mean by channel without the ground, in % of the
    light."""
    gas = smooth(jnp.asarray(z), parts())
    at = sky.light.pixels(gas)
    more = sky.light.left(at + sky.light.unit) - sky.light.left(at)
    shape = np.asarray(more) @ sky.whiten.T
    shape /= np.linalg.norm(shape, axis=-1, keepdims=True)
    core = np.asarray(at) > CONFIG["core"] * sky.light.unit
    left = seen - np.asarray(sky.light.spectra(gas))

    def split(values):
        white = values[core] @ sky.whiten.T
        like = (white * shape[core]).sum(-1) ** 2
        return np.array([like.mean(), ((white**2).sum(-1) - like).mean()])

    methane, rest = split(left + piece) - split(piece)
    return dict(
        methane=float(methane),
        rest=float(rest),
        mean=(100 * left[core].mean(0)).tolist(),
        pixels=int(core.sum()),
    )


def faults(sky, piece):
    """One leak, seen with one thing at a time that the model doesn't know: what the fit
    says, and what it leaves."""
    rate, calm = STATION["rate"], STATION["wind"]
    gas = smooth(of_rate(rate), parts())
    with np.load(HERE / "fits/fine.npz") as f:
        k = CONFIG["ragged"]
        torn, wind = jnp.array(f["gas"][k] * rate), float(f["worlds"][k, 0])
    lights = {n: sky.light_of(kept) for n, kept in sky.wrong.items()}
    cases = {
        "none": (sky.light, gas, calm),
        "torn": (sky.light, torn, wind),
        **{n: (light, gas, calm) for n, light in lights.items()},
    }
    out = {}
    for name, (light, what, speed) in cases.items():
        seen = np.asarray(light.spectra(what))
        fit = fit_ways(sky.light, looked(sky, seen + piece))["one"]
        out[name] = leftovers(sky, seen, piece, fit["z"]) | dict(
            rate=fit["line"] * speed * HOUR, bar=fit["bar"], own=fit["own"], wind=speed
        )
    return out


def looked(sky, light):
    """ln(light) less that of the ground, in the few directions that a fit looks at."""
    return jnp.array(light @ np.asarray(sky.light.basis))


def station(sky, piece):
    """The smooth leak of the station in the light: pictures in the channel that methane
    darkens most, the spectra of a few pixels, and three fits of them, as % of light
    that is missing."""
    gas = smooth(of_rate(STATION["rate"]), parts())
    seen = np.asarray(sky.light.spectra(gas)) + piece
    channel = int(sky.faint.argmin())
    turn = PLUME["turn"] * STATION["z"][0]
    spots = [
        (LEAK[0] + np.sin(turn) * m / SIZE, LEAK[1] + np.cos(turn) * m / SIZE)
        for m in CONFIG["shown"]["ways"]
    ]
    aside, along = CONFIG["shown"]["ground"]
    spots.append((LEAK[0] + aside / SIZE, LEAK[1] + along / SIZE))
    spots = [tuple(int(v) for v in s) for s in spots]
    missing = lambda ln: 100 * (1 - np.exp(ln))
    out = dict(
        channel=float(sky.nm[channel]),
        nm=sky.nm.tolist(),
        seen=missing(seen[..., channel]).tolist(),
        ways=[*CONFIG["shown"]["ways"], "ground"],
        spots=[list(s) for s in spots],
        spectra=[missing(seen[s]).tolist() for s in spots],
        fits={},
    )
    for name, fit in fit_ways(sky.light, looked(sky, seen)).items():
        z = jnp.array(fit["z"])
        if name == "line":
            at = np.asarray(smooth(z, parts(fine=1)))[..., None]
            light = at / sky.light.unit * sky.faint
        elif name == "curve":
            light = np.asarray(sky.light.left(smooth(z, parts(fine=1))))
        else:
            light = np.asarray(sky.light.spectra(smooth(z, parts())))
        out["fits"][name] = dict(
            rate=fit["line"] * STATION["wind"] * HOUR,
            bar=fit["bar"],
            own=fit["own"],
            picture=missing(light[..., channel]).tolist(),
            spectra=[missing(light[s]).tolist() for s in spots],
        )
    return out


def torn_plumes():
    """The leak over the truth for the torn plumes, by way and size, with the wind at
    10 m; and how much the light adds to what the map says, plume by plume."""
    with np.load(HERE / "fits/fine.npz") as f:
        rates, winds = f["rates"], f["worlds"][:, 0]
    with np.load(HERE / "fits/ragged.npz") as f:
        found = f["found"]
    ratio = found[..., 0] * (HOUR * winds / rates)[:, None]
    low, high = CONFIG["classes"]
    groups = [rates > 0, rates < low, (rates >= low) & (rates < high), rates >= high]
    return dict(
        ways={
            way: [
                spread(ratio[g, k]) | dict(bar=float(np.median(found[g, k, 1])))
                for g in groups
            ]
            for k, way in enumerate(WAYS)
        },
        count=[int(g.sum()) for g in groups],
        rates=rates.tolist(),
        more=(found[:, 2, 0] / found[:, 0, 0]).tolist(),
    )


def published(sky):
    """The published leaks that stand alone, fitted in the real light."""
    plumes = json.loads((REPORTS / "ftm-mass-balance/fits/published.json").read_text())
    lines = json.loads((REPORTS / "ftm-mass-balance/fits/lines.json").read_text())
    (up, down), (left, right) = CONFIG["around"]
    out = []
    for p in plumes:
        if p["name"] not in CONFIG["published"]:
            continue
        rows = slice(max(p["row"] + up, 0), p["row"] + down)
        columns = slice(max(p["column"] + left, 0), p["column"] + right)
        leak = p["row"] - rows.start + 0.5, p["column"] - columns.start + 0.5
        # a wind from the west blows to the right, less how far the rows are turned
        towards = np.radians(p["from"] - 270 + lines["tilt"])
        fits = fit_ways(
            sky.light, looked(sky, sky.cube[rows, columns]), leak, float(towards)
        )
        out.append(
            {k: p[k] for k in ("name", "rate", "spread", "wind", "wind_spread")}
            | {
                w: dict(
                    rate=f["line"] * p["wind"] * HOUR,
                    bar=f["bar"],
                    own=f["own"],
                    turn=float(
                        np.degrees(PLUME["turn"] * f["z"][1]) - np.degrees(towards)
                    ),
                )
                for w, f in fits.items()
            }
        )
    return out


if __name__ == "__main__":
    sky = Sky()
    piece = sky.piece(np.random.default_rng(STATION["seed"]))
    save(
        "one_fit",
        dict(
            rate=STATION["rate"],
            wind=STATION["wind"],
            size=sky.size,
            noise=sky.noise,
            leak=LEAK,
            station=station(sky, piece),
            faults=faults(sky, piece),
            sizes=CONFIG["sizes"],
            handovers=handovers(sky),
            torn=torn_plumes(),
            published=published(sky),
        ),
    )
