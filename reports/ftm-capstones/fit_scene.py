"""The numbers of tutorial 35.1: one picture of Tanager-1 goes from light to kilograms
an hour, and plumes of known leaks go through the same steps in the same picture."""

import json

import numpy as np

from chain import (
    CONFIG as CHAIN,
    Picture,
    Winds,
    laid,
    mass_and_length,
    smooth_ground,
    torn,
)
from geophysix.wind import wind_direction
from shelf import HERE, save
from scipy.ndimage import binary_dilation, gaussian_filter

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


from balance import calibrate, line  # isort: skip
from hunt import crossing  # isort: skip


CONFIG = read_settings(__file__)
FETCHED = read_settings(HERE / "fetch_weather.py")
WIND = read_settings(HERE.parent / "ftm-near-ground/fit_winds.py")
WINDS = json.loads((HERE.parent / "ftm-near-ground/fits/winds.json").read_text())
HOUR = 3600.0
HALF = CONFIG["half"]


# ---- the wind
def last(when, wind, turn, now):
    """An airport's last report before a minute."""
    k = np.flatnonzero(when <= np.datetime64(now))[-1]
    comes_from = (
        None if np.isnan(turn[k]) else float(turn[k])
    )  # calm, or from all sides
    return dict(when=str(when[k]), wind=float(wind[k]), turn=comes_from)


def model_wind(name, at, when):
    """HRRR's wind at a place and a minute, between two hours: m/s, and where it comes
    from   [degrees]."""
    with np.load(HERE / "data/weather.npz") as f:
        first = len(name) + 1
        w = {k[first:]: f[k] for k in f.files if k.startswith(f"{name}_")}
    near = np.hypot(
        w["latitude"][0] - at[0],
        (w["longitude"][0] - at[1]) * np.cos(np.radians(at[0])),
    )
    r, c = np.unravel_index(near.argmin(), near.shape)
    hours = (w["hours"] - w["hours"][0]) / np.timedelta64(1, "h")
    now = (np.datetime64(when) - w["hours"][0]) / np.timedelta64(1, "h")
    u, v = (np.interp(now, hours, w[k][:, r, c]) for k in ("east", "north"))
    grid = WIND["grid"]
    lean = np.radians(np.sin(np.radians(grid["touches"])) * (at[1] - grid["middle"]))
    u, v = np.cos(lean) * u + np.sin(lean) * v, np.cos(lean) * v - np.sin(lean) * u
    return dict(
        wind=float(np.hypot(u, v)),
        turn=float(wind_direction(u, v)),
        depth=float(np.interp(now, hours, w["depth"][:, r, c])),
        cells=np.hypot(w["east"], w["north"])[:, r - 1 : r + 2, c - 1 : c + 2],
        airports={
            k: last(w[f"at_{k}_when"], w[f"at_{k}_wind"], w[f"at_{k}_turn"], when)
            for k in FETCHED["scenes"][name]["airports"]
        },
    )


# ---- plumes of known leaks in the same picture
def places(scene, finds, count, rng):
    """Pixels to put a leak on: whole pieces of ground, away from every find."""
    free = np.zeros(scene.shape, bool)
    free[HALF:-HALF, HALF:-HALF] = True
    found = np.zeros(scene.shape, bool)
    for f in finds:
        found[f["at"]] = True
    free &= scene.sees & ~binary_dilation(found, iterations=CONFIG["away"])
    return rng.permutation(np.argwhere(free))[:count]


def piece(at):
    return np.s_[at[0] - HALF : at[0] + HALF + 1, at[1] - HALF : at[1] + HALF + 1]


def lowered(reading, more):
    """A piece of the map with a plume, less the plume's own weight on the running
    middle of the ground."""
    return reading + more - smooth_ground(reading + more) + smooth_ground(reading)


def one_plume(scene, gas, rate, turn, at):
    """What the chain makes of a leak: with the picture's noise and without it."""
    middle = (HALF, HALF)
    here = laid(gas, turn, (2 * HALF + 1,) * 2, middle, scene.pixel) / scene.unit
    more = scene.reads(rate * here)
    row = []
    for ground in (scene.gas_map[piece(at)], 0 * more):
        reading = lowered(ground, more)
        soft = gaussian_filter(reading, 1.0)
        near = CONFIG["near"]
        box = np.s_[HALF - near : HALF + near + 1, HALF - near : HALF + near + 1]
        top = np.unravel_index(soft[box].argmax(), soft[box].shape)
        source = tuple(HALF - near + int(t) for t in top)
        mask = scene.size_up(reading, source)[0]
        size = mass_and_length(reading, mask, scene, source).get(CONFIG["length"])
        row += list(size or (np.nan, np.nan))
    return row


def trials(scene, finds, rng):
    """Leaks of every size in the picture: the rate, the wind, and mass and length as
    the chain reads them, with the ground's noise and without."""
    gas, winds = torn()
    count = CONFIG["leaks"]["count"]
    which = np.arange(count) % len(gas)
    rates = np.exp(rng.uniform(*np.log(CONFIG["leaks"]["rates"]), count))
    turns = rng.uniform(0, 2 * np.pi, count)
    spots = places(scene, finds, count, rng)
    rows = np.array(
        [
            one_plume(scene, gas[k], q, t, at)
            for k, q, t, at in zip(which, rates, turns, spots, strict=True)
        ]
    )
    return dict(
        which=which, rate=rates, wind=winds[which], mass=rows[:, 0], length=rows[:, 1],
        quiet_mass=rows[:, 2], quiet_length=rows[:, 3],
    )  # fmt: skip


# ---- one error bar
class Links:
    """What each step adds to the logarithm of the rate, learned from leaks that were put
    in. `learn` are the trials that it may look at."""

    def __init__(self, d, learn, near):
        usable = learn & (d["mass"] > 0) & (d["quiet_mass"] > 0)
        wind, rate = d["wind"][usable], d["rate"][usable]
        per_length = d["mass"][usable] / d["length"][usable]
        quiet = d["quiet_mass"][usable] / d["quiet_length"][usable]
        self.rule = calibrate(wind, rate / HOUR / per_length)
        self.still = calibrate(wind, rate / HOUR / quiet)
        says = lambda k, m: np.log(line(k, wind) * m * HOUR / rate)
        self.mass = d["mass"][usable]
        self.whole = -says(self.rule, per_length)
        self.shape = -says(self.still, quiet)
        self.near = near

    def like(self, mass):
        """The trials that left about as much gas in the map."""
        return np.abs(np.log(self.mass / mass)) < np.log(self.near)

    def rate(self, mass, length, winds):
        """kg/h for each wind   [m/s]."""
        return line(self.rule, winds) * mass / length * HOUR

    def draws(self, mass, length, winds, rng, without=(), light=CONFIG["light"]):
        """Rates that fit a mass, a length and some winds. A link in `without` is
        perfect."""
        like, count = self.like(mass), len(winds)
        pick = rng.choice(np.flatnonzero(like), count)
        off = self.whole[pick]
        if "picture" in without:
            off = self.shape[pick]
        if "shape" in without:
            off = self.whole[pick] - self.shape[pick]
        if {"picture", "shape"} <= set(without):
            off = 0
        lit = 0 if "light" in without else light * rng.standard_normal(count)
        if "wind" in without:
            winds = np.full(count, np.median(winds))
        return self.rate(mass, length, winds) * np.exp(off + lit)


def bar(draws):
    low, middle, high = np.quantile(draws, [0.05, 0.5, 0.95])
    return dict(half=middle, likely=[low, high], log=float(np.std(np.log(draws))))


NAMES = ("light", "picture", "shape", "wind")


def budget(links, mass, length, winds, rng):
    """The bar with every link, with one alone, and with one made perfect."""
    draws = lambda *out: links.draws(mass, length, winds, rng, out)
    bars = lambda *out: bar(draws(*out))
    edges = np.geomspace(*CONFIG["bins"])
    shares = []
    for k in range(2 ** len(NAMES)):  # which links are perfect, one bit each
        made = draws(*(n for i, n in enumerate(NAMES) if k >> i & 1))
        shares.append(dict(bars=np.histogram(made, edges)[0] / len(made), **bar(made)))
    return dict(
        names=NAMES,
        edges=edges,
        shares=shares,
        all=bars(),
        alone={n: bars(*(m for m in NAMES if m != n)) for n in NAMES},
        without={n: bars(n) for n in NAMES},
    )


def exam(d, links, test, hrrr, rng):
    """Leaks that taught nothing go through the whole chain, with a wind that the model
    could have said: how often does a bar hold the leak?"""
    rows = []
    for i in np.flatnonzero(test & (d["mass"] > 0)):
        if links.like(d["mass"][i]).sum() < CONFIG["fewest"]:
            continue
        said = hrrr.said_for(d["wind"][i], rng)
        mass = d["mass"][i] * np.exp(CONFIG["light"] * rng.standard_normal())
        winds = hrrr.draw(said, CONFIG["draws"] // 10, rng)
        draws = links.draws(mass, d["length"][i], winds, rng)
        sure = links.draws(mass, d["length"][i], np.full(len(winds), said), rng)
        low, middle, high = np.quantile(draws, [0.05, 0.5, 0.95])
        rows.append(
            [
                d["rate"][i],
                low,
                middle,
                high,
                np.mean(draws < d["rate"][i]),
                np.mean(sure < d["rate"][i]),
            ]  # fmt: skip
        )
    rows = np.array(rows)
    inside = lambda c: [float(np.mean(np.abs(c - 0.5) < v / 2)) for v in LEVELS]
    return dict(
        count=len(rows),
        levels=LEVELS,
        holds=inside(rows[:, 4]),
        no_wind=inside(rows[:, 5]),
        rows=rows[:, :4],
    )


LEVELS = CONFIG["levels"]


# ---- how small a leak this picture shows
def found(scene, gas, rate, turn, at):
    """Whether a leak makes a find, and how much of its light methane explains."""
    box = piece(at)
    here = laid(gas, turn, (2 * HALF + 1,) * 2, (HALF, HALF), scene.pixel) / scene.unit
    reading = lowered(scene.gas_map[box], scene.reads(rate * here))
    score = gaussian_filter(reading, CHAIN["blur"]) / scene.soft[CHAIN["blur"]]
    names, _ = touching_groups(score > CHAIN["line"], CHAIN["least"])
    near = CONFIG["near"]
    own = names[HALF - near : HALF + near + 1, HALF - near : HALF + near + 1]
    if not own.any():
        return False, 0.0
    mask = names == np.bincount(own[own > 0]).argmax()
    return True, scene.methane_share(
        mask, scene.flat[box] + scene.darker(rate * here).astype("float32")
    )


def smallest(scene, finds, rng):
    rule = CONFIG["smallest"]
    rates = np.geomspace(*rule["rates"])
    gas, winds = torn()
    some = np.flatnonzero((winds > rule["winds"][0]) & (winds < rule["winds"][1]))
    which = rng.choice(some, rule["count"], replace=False)
    turns = rng.uniform(0, 2 * np.pi, rule["count"])
    spots = places(scene, finds, rule["count"], rng)
    seen = np.array(
        [
            [found(scene, gas[k], q, t, at) for q in rates]
            for k, t, at in zip(which, turns, spots, strict=True)
        ]
    )
    hit, share = seen[..., 0] > 0, seen[..., 1]
    return dict(
        rates=rates,
        found=hit.mean(0),
        kept=(hit & (share > CONFIG["share"])).mean(0),
        half=crossing(rates, hit.mean(0)),
        half_kept=crossing(rates, (hit & (share > CONFIG["share"])).mean(0)),
        count=rule["count"],
    )


# ---- the one find that is left
def bright_ground(scene, mask):
    """How the light of pads elsewhere in the picture differs from that of their
    surroundings: pixels much brighter than the ground around them."""
    rise = scene.grey / np.median(scene.grey)
    rise = rise - smooth_ground(rise)
    here = scene.clean & ~binary_dilation(mask, iterations=CONFIG["away"])
    pads, plain = here & (rise > CONFIG["pad"]), here & (np.abs(rise) < CONFIG["plain"])
    return scene.flat[pads].mean(0) - scene.flat[plain].mean(0)


def light_of(scene, mask, rng):
    """The light of a find over that of the ground around it, in each channel, what its
    gas should do to it, and how far the same pixels differ elsewhere."""
    rows, columns = np.nonzero(mask)
    top, left = rows.min(), columns.min()
    shape = (np.ptp(rows) + 1, np.ptp(columns) + 1)
    ring = binary_dilation(mask, iterations=CHAIN["ring"][1]) & ~binary_dilation(
        mask, iterations=CHAIN["ring"][0]
    )
    r, c = np.nonzero(ring)
    odd = lambda a, b: (
        scene.flat[rows + a, columns + b].mean(0) - scene.flat[r + a, c + b].mean(0)
    )
    elsewhere = []
    while len(elsewhere) < CONFIG["elsewhere"]:
        to = [int(rng.integers(20, n - m - 20)) for n, m in zip(scene.shape, shape)]
        a, b = to[0] - top, to[1] - left
        if scene.clean[rows + a, columns + b].all() and scene.clean[r + a, c + b].all():
            elsewhere.append(odd(a, b))
    gas = np.maximum(scene.gas_map, 0)
    made = scene.darker(np.where(mask, gas, 0)[mask][None])[0].mean(0)
    seen = odd(0, 0)
    flat = lambda v: v - v.mean()  # a darker or brighter ground isn't gas
    pads = bright_ground(scene, mask)
    terms = np.stack([made, pads, np.ones(scene.bands)], 1)
    parts = np.linalg.lstsq(terms, seen)[0]
    inverse = np.linalg.inv(scene.cov)
    terms[:, 0] = scene.faint
    both = np.linalg.solve(terms.T @ inverse @ terms, terms.T @ inverse @ seen)
    return dict(
        nm=scene.nm,
        seen=flat(seen),
        made=flat(made),
        with_pad=flat(terms[:, 1:] @ parts[1:] + parts[0] * made),
        times=float(parts[0]),
        gas=dict(filter=float(seen @ scene.weights), with_pad=float(both[0])),
        usual=np.std([flat(e) for e in elsewhere], axis=0),
        share=scene.methane_share(mask),
    )


def heading(scene, mask, source):
    """Where the gas comes from, as a wind's direction: the line through the plume's
    weight   [degrees]."""
    w = np.where(mask, np.maximum(scene.gas_map, 0), 0)
    lat, lon = ((w * v).sum() / w.sum() for v in (scene.latitude, scene.longitude))
    east = (lon - scene.longitude[source]) * np.cos(np.radians(lat))
    return float(wind_direction(east, lat - scene.latitude[source]))


def by_line(scene, source, links, wind):
    """Mass, length and rate of the find, for each line that its outline could take."""
    rows = []
    for height in np.linspace(*CONFIG["lines"]):
        mask, sizes = scene.size_up(scene.gas_map, source, line=height)
        mass, length = sizes[CONFIG["length"]]
        rows.append(
            dict(
                line=height,
                mass=mass,
                length=length,
                rate=float(links.rate(mass, length, wind)),
                mask=crop(mask, source, CONFIG["show"]).astype(int),
            )
        )
    return rows


def catalogue(scene, finds):
    """What Carbon Mapper published of the same minute, and the find next to each."""
    rows = []
    for p in json.loads((HERE / "data/catalogue.json").read_text()):
        at = scene.where(*p["at"])[0]
        away = [
            float(np.hypot(*((np.array(f["at"]) - at) * scene.pixel))) for f in finds
        ]
        k = int(np.argmin(away))
        rows.append(p | dict(pixel=at, find=k, away=away[k]))
    return rows


def crop(values, at, half):
    """A square of a map around a pixel, with zeros outside the picture."""
    padded = np.pad(values, half)
    return padded[at[0] : at[0] + 2 * half + 1, at[1] : at[1] + 2 * half + 1]


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    scene = Picture("midland")
    finds, below = scene.finds(), scene.finds(-1)
    d = trials(scene, finds, rng)
    learn = np.arange(len(d["rate"])) % 2 == 0
    left = [f for f in finds if f["share"] > CONFIG["share"]]
    if len(left) != 1:
        raise ValueError(f"{len(left)} finds are left, and the page is about one")
    source = left[0]["at"]
    place = float(scene.latitude[source]), float(scene.longitude[source])
    wind = model_wind("midland", place, CONFIG["when"])
    hrrr = Winds(WINDS["bars"]["fine"]["rule"])
    winds = hrrr.draw(wind["wind"], CONFIG["draws"], rng)
    mask, sizes = scene.size_up(scene.gas_map, source)
    mass, length = sizes[CONFIG["length"]]
    core = scene.size_up(scene.gas_map, source, line=CONFIG["core"])[0]
    links = Links(d, learn, CONFIG["like"])
    show = CONFIG["show"]
    save(
        "scene",
        dict(
            picture=dict(
                noise=scene.noise,
                soft=scene.soft[CHAIN["blur"]],
                pixel=scene.pixel,
                square=scene.square,
                used=float(scene.sees.mean()),
                unit=scene.unit,
            ),
            finds=[
                f
                | dict(
                    place=[
                        float(v[f["at"]]) for v in (scene.latitude, scene.longitude)
                    ],
                    gas=crop(scene.gas_map, f["at"], show).round().astype(int),
                    light=(
                        100 * crop(scene.grey / np.median(scene.grey), f["at"], show)
                    )
                    .round()
                    .astype(int),
                )
                for f in finds
            ],
            below=[f["share"] for f in below],
            leak=dict(
                source=source,
                place=place,
                mass=mass,
                length=length,
                sizes=sizes,
                mask=crop(mask, source, show).astype(int),
                lines=by_line(scene, source, links, wind["wind"]),
                comes_from=heading(scene, mask, source),
                light=light_of(scene, core, rng),
            ),
            wind=wind | dict(draws=bar(winds), blur=float(hrrr.blur(wind["wind"]))),
            rule=links.rule,
            like=int(links.like(mass).sum()),
            plain=float(links.rate(mass, length, wind["wind"])),
            budget=budget(links, mass, length, winds, rng),
            exam=exam(d, links, ~learn, hrrr, rng),
            smallest=smallest(scene, finds, rng),
            speeds=dict(
                wind=np.linspace(*CHAIN["said"]),
                chance=hrrr.chance(np.linspace(*CHAIN["said"]), wind["wind"]),
                rate=links.rate(mass, length, np.linspace(*CHAIN["said"])),
            ),
            catalogue=catalogue(scene, finds),
        ),
    )
    np.savez_compressed(
        HERE / "fits/scene.npz",
        gas=scene.gas_map.round().astype("i2"),
        grey=scene.grey.astype("f4"),
        mask=mask,
        **{f"trial_{k}": v for k, v in d.items()},
    )
