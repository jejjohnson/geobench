"""The layer with almost no oxygen, from all bottles: where it begins, how thick it is, and how sure we are.

    python reports/gp-ocean-oxygen/maps.py

Joint draws of the whole ocean in squares of 2° and layers of 25 and 50 m, each place from its 200 closest neighbours
among the bottles and the places before it. About 25 minutes. Writes `fits/maps.npz` and `fits/maps.json`.
"""

import json
import time

import jax
import jax.numpy as jnp
import model
import numpy as np
import pyrox_gp as px

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEP, DRAWS = CONFIG["step"], CONFIG["draws"]
WIDE = CONFIG[
    "wide"
]  # neighbours of a place: between the tracks of the ships, the closest 30 all hang at one or two stations
NARROW = CONFIG["narrow"]  # and what the volume would be with fewer
MANY, SOME = (
    CONFIG["many"],
    CONFIG["some"],
)  # neighbours, and places, to judge the map and the draws with
DEPTHS = np.r_[
    np.arange(*CONFIG["upper"]), np.arange(*CONFIG["lower"])
]  # the middles of the layers
THICK = np.r_[np.full(20, 25.0), np.full(20, 50.0)]
# from the Isthmus of Tehuantepec to Colombia: what lies north-east of this line is the Atlantic
SPINE = np.array(CONFIG["spine"])


def sea():
    """The share of each 2° square that is Pacific and deeper than each layer, (40, 30, 70)."""
    floor = -np.load(model.HERE / "data/heights.npy").astype(float)
    lat, lon = -29.75 + 0.5 * np.arange(120), 150.25 + 0.5 * np.arange(280)
    line = np.interp(lon, SPINE[:, 0], SPINE[:, 1], left=np.inf, right=-4)
    floor[(lat[:, None] > line) & (lon > 260)] = -1
    return np.stack(
        [(floor > depth).reshape(30, 4, 70, 4).mean((1, 3)) for depth in DEPTHS]
    )


def begins(oxygen, wet):
    """The first depth with less than LOW, straight between two layers, and NaN where there is none: (40, C) → (C,)."""
    low = (oxygen < model.LOW) & wet
    first = low.argmax(0)
    column = np.arange(oxygen.shape[1])
    before = np.maximum(first - 1, 0)
    a, b = oxygen[before, column], oxygen[first, column]
    part = np.where(first > 0, (a - model.LOW) / np.where(a > b, a - b, 1.0), 1.0).clip(
        0, 1
    )
    return np.where(
        low.any(0), DEPTHS[before] + part * (DEPTHS[first] - DEPTHS[before]), np.nan
    )


if __name__ == "__main__":
    fitted = json.loads((model.HERE / "fits/settings.json").read_text())
    theta, bottles, share = fitted["settings"], model.load(), sea()
    mean = model.profile(bottles)
    y = jnp.asarray(bottles.oxygen - np.interp(bottles.depth, model.LEVELS, mean))
    x, k, nugget = bottles.x, model.kernel(theta), theta["noise"] ** 2
    layer, row, column = np.nonzero(share > 0)
    lon, lat = 151.0 + STEP * column, -29.0 + STEP * row
    there = model.places(lon, lat, DEPTHS[layer])
    base = np.interp(DEPTHS[layer], model.LEVELS, mean)
    print(len(there), "places", flush=True)
    begin, seconds = time.perf_counter(), {}
    best, variance = model.predict(
        theta, jnp.asarray(x), y, jnp.asarray(there), WIDE, chunk=128
    )
    seconds["map"] = time.perf_counter() - begin

    # the bottles first, then the places, spread out; a prediction needs no neighbours among the bottles
    begin = time.perf_counter()
    order = model.spread_out(theta, there)
    prior = px.VecchiaGPPrior(
        k, jnp.asarray(x), jnp.full((len(x), 1), -1), jitter=0.0, chunk_size=128
    )
    posterior = prior.condition(y, jnp.asarray(nugget))

    def draw(count):
        out = np.empty((DRAWS, len(there)), "f4")
        out[:, order] = posterior.sample(
            jax.random.key(CONFIG["seed"]),
            jnp.asarray(there[order]),
            DRAWS,
            num_neighbors=count,
        )
        return out + base.astype("f4")

    draws = draw(WIDE)
    seconds["draws"] = time.perf_counter() - begin
    print(seconds, flush=True)

    # squares × layers, one table per draw
    area = (STEP * 111.2) ** 2 * np.cos(np.radians(lat))  # km²
    volume = lambda o: float(
        np.sum((o < model.LOW) * share[layer, row, column] * area * THICK[layer]) / 1e9
    )  # noqa: E731, 10⁶ km³
    volumes = {
        str(count): np.array([volume(one) for one in table])
        for count, table in ((WIDE, draws), *((few, draw(few)) for few in NARROW))
    }
    volumes = {
        count: [v.mean(), *np.quantile(v, [0.025, 0.975])]
        for count, v in volumes.items()
    }
    print(volumes, flush=True)

    def top(o):
        table = np.full((len(DEPTHS), 30 * 70), 1e3)
        table[layer, row * 70 + column] = o
        return begins(table, share.reshape(len(DEPTHS), -1) > 0)

    tops = np.stack([top(one) for one in draws]).astype("f4")
    there_is = np.isfinite(tops).mean(0)
    with np.errstate(all="ignore"):
        middle, low, high = np.nanquantile(tops, [0.5, 0.025, 0.975], axis=0)
    # both against a map with many more neighbours, at some of the places
    some = np.random.default_rng(CONFIG["seed_main"]).choice(
        len(there), SOME, replace=False
    )
    close, exact_bar = model.predict(
        theta, jnp.asarray(x), y, jnp.asarray(there[some]), MANY, chunk=32
    )
    middle_of_draws = draws.mean(0) - base

    def judge(mean, bar):
        return dict(
            off=np.sqrt(np.mean((mean[some] - close) ** 2)), bar=bar[some].mean()
        )

    few, few_variance = model.predict(
        theta, jnp.asarray(x), y, jnp.asarray(there[some])
    )
    check = dict(
        few=dict(
            off=np.sqrt(np.mean((few - close) ** 2)), bar=np.sqrt(few_variance).mean()
        ),
        map=judge(best, np.sqrt(variance)),
        draws=judge(middle_of_draws, draws.std(0)),
        many=dict(off=0.0, bar=np.sqrt(exact_bar).mean()),
    )
    at = {
        f"{lon_}W_{lat_}N": [
            float(v[((lat_ + 30) // 2) * 70 + (360 - lon_ - 150) // 2])
            for v in (middle, low, high, there_is)
        ]
        for lon_, lat_ in (
            (110, 10),
            (110, 14),
            (110, -10),
            (85, -10),
            (130, 10),
            (150, 10),
        )
    }
    out = dict(
        places=len(there),
        draws=DRAWS,
        volume=volumes,
        volume_of_mean=volume(draws.mean(0)),
        seconds=seconds,
        check=check,
        top=at,
    )
    print(json.dumps(out, default=float, indent=1))
    (model.HERE / "fits/maps.json").write_text(json.dumps(out, default=float) + "\n")
    np.savez_compressed(
        model.HERE / "fits/maps.npz",
        top=middle,
        low=low,
        high=high,
        share=there_is.astype("f4"),
        index=np.ravel_multi_index((layer, row, column), share.shape).astype("i4"),
    )
