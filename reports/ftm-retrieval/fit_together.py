"""Tutorial 15.3: methane, water and the colour of the ground in one retrieval, on the
same fields a week apart."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from sky import HERE, Air, every, joint, save, scene, shapes

from air import WATER, kilograms
from ground import learn, score, without_levels
from radtrax.atmosphere import AVOGADRO_PER_MOL, CM2_PER_M2
from scene import read_scene

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TERMS = read_settings(HERE / "sky.py")["full"]["terms"]
# what is in the state: the water or not, and how many shapes of the ground
WAYS = {
    "gas": (False, 1),
    "water": (True, 1),
    "ground": (False, TERMS),
    "all": (True, TERMS),
}


def greenness(name):
    """(near infrared - red) / (near infrared + red) of every pixel."""
    data = read_scene(name)
    share = {}
    for colour in ("red", "infrared"):
        centre, sunlight = CONFIG["green"][colour]
        at = int(np.abs(data.wavelength.values - centre).argmin())
        share[colour] = data.radiance.values[..., at] / sunlight
    return (share["infrared"] - share["red"]) / (share["infrared"] + share["red"])


class Day:
    """One of the two scenes, its light model and the pixels with enough light."""

    def __init__(self, name):
        data = scene(name)
        self.air = Air(data)
        light = data.radiance.values
        self.use = light.mean(-1) > CONFIG["dark"]["mean"]
        self.use &= light.min(-1) > CONFIG["dark"]["least"]
        self.ln = np.log(light[self.use])
        # R^(-1/2) for the logarithm of the light: the noise is relative
        self.weight = (light / np.sqrt(data.variance.values))[self.use]
        green = greenness(name)
        self.green = green[self.use]
        self.picture = green

    def read(self, water, terms, ln=None, weight=None):
        """The retrieval of every pixel, with or without the water in the state."""
        out = every(
            joint(self.air, terms, water),
            self.ln if ln is None else ln,
            self.weight if weight is None else weight,
        )
        out["gas"] = 1e4 * out["x"][:, int(water)]
        out["said"] = 1e4 * out["sd"][:, int(water)]
        return out

    def kinds(self, values, some=slice(None)):
        """The middle value over bare soil, over what is between, and over crops."""
        green = self.green[some]
        bare, crop = CONFIG["green"]["bare"], CONFIG["green"]["crop"]
        which = (
            green < bare,
            (green >= bare) & (green < crop),
            green >= crop,
        )
        return [float(np.median(values[w])) for w in which]

    def told(self, values, some=slice(None)):
        """The middle of a map, and half of what two thirds of the pixels span."""
        low, middle, high = np.percentile(values, [16, 50, 84])
        return dict(
            middle=float(middle),
            scatter=float((high - low) / 2),
            kinds=self.kinds(values, some),
        )

    def picture_of(self, values):
        """A map of the piece that is shown; pixels without enough light are zero."""
        out = np.zeros(self.use.shape)
        out[self.use] = values
        return cut(out)


def cut(values):
    """The piece of a map that is shown."""
    (top, bottom), (west, east) = CONFIG["crop"]["rows"], CONFIG["crop"]["columns"]
    return values[top:bottom, west:east].round(3).tolist()


def covering(day, terms):
    """What the gas and the water do to ln(light), and how much gas an error in the
    water makes when the water isn't in the state."""
    air, zero = day.air, jnp.zeros(2)
    J = np.asarray(jax.jacfwd(lambda x: air(x[0], x[1]))(zero))  # (B, 2)
    w = np.median(day.weight, 0)
    K = np.c_[J[:, 1], shapes(air.nm, terms)] * w[:, None]
    fake = np.linalg.lstsq(K, J[:, 0] * w * np.log1p(CONFIG["wrong"]), rcond=None)[0]
    return float(1e4 * fake[0]), J


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    days = {name: Day(name) for name in CONFIG["days"]}
    plant = CONFIG["planted"]
    out, found = {}, {}
    for name, day in days.items():
        ways, maps = {}, {}
        for way, (water, terms) in WAYS.items():
            r = day.read(water, terms)
            ways[way] = day.told(r["gas"]) | dict(
                said=float(np.median(r["said"])), misfit=float(np.median(r["misfit"]))
            )
            maps[way] = day.picture_of(r["gas"] - ways[way]["middle"])
            found[name, way] = r
        r = found[name, "all"]
        pixels = rng.choice(len(day.ln), plant["pixels"], replace=False)
        extra = np.log(day.air.print.kept([plant["gas"]])[0])
        again = day.read(
            True, TERMS, day.ln[pixels] + extra, day.weight[pixels]
        )
        filtered, sigma = score(day.ln[None], *learn(day.ln), day.air.print.faint())
        filtered = filtered[0]
        maps["filter"] = day.picture_of(filtered)
        f = day.air.print
        water = float(f.air.column("H2O"))  # molecules per cm2
        water = float(water * CM2_PER_M2 / AVOGADRO_PER_MOL * WATER)  # kg m-2
        sweep = []
        some = slice(None, None, CONFIG["every"])
        for terms in CONFIG["sweep"]:
            s = day.read(True, terms, day.ln[some], day.weight[some])
            sweep.append(
                day.told(s["gas"], some)
                | dict(
                    terms=terms,
                    said=float(np.median(s["said"])),
                    misfit=float(np.median(s["misfit"])),
                )
            )
        fakes = {str(n): covering(day, n)[0] for n in (1, TERMS)}
        J = covering(day, TERMS)[1]
        inside = np.full(day.use.shape, np.nan)
        inside[day.use] = r["gas"]
        level = without_levels(inside, day.use)
        low, high = np.nanpercentile(level, [16, 84])
        out[name] = dict(
            path=f.path,
            noise=float(np.median(1 / day.weight)),  # of the light
            pixels=len(day.ln),
            kinds=[
                float((day.green < CONFIG["green"]["bare"]).mean()),
                float((day.green >= CONFIG["green"]["crop"]).mean()),
            ],
            table_error=day.air.error,
            column=float(kilograms(f.air).sum() / f.unit),  # ppm m
            ways=ways,
            filter=day.told(filtered) | dict(said=sigma),
            sweep=sweep,
            levelled=float((high - low) / 2),
            data=np.median(r["data"], 0).tolist(),
            alike=np.median(r["alike"], 0).tolist(),
            water=dict(
                middle=float(np.exp(np.median(r["x"][:, 0])) * water),
                spread=(np.exp(np.percentile(r["x"][:, 0], [16, 84])) * water).tolist(),
                said=float(np.median(r["sd"][:, 0])),
                kinds=[water * np.exp(v) for v in day.kinds(r["x"][:, 0])],
                standard=water,
            ),
            planted=float((again["gas"] - r["gas"][pixels]).mean()),
            planted_scatter=float((again["gas"] - r["gas"][pixels]).std()),
            fakes=fakes,
            slopes=dict(gas=J[:, 1].tolist(), water=J[:, 0].tolist()),
            left=r["left"].mean(0).tolist(),
            maps=maps | dict(green=cut(day.picture)),
        )
    one, two = (out[n] for n in CONFIG["days"])
    both = days[CONFIG["days"][0]].use & days[CONFIG["days"][1]].use
    pairs = {}
    for way in WAYS:
        flat = []
        for name, day in days.items():
            whole = np.zeros(day.use.shape)
            whole[day.use] = found[name, way]["gas"]
            flat.append(whole[both])
        pairs[way] = float(np.corrcoef(flat)[0, 1])
    # a plume over air that the model takes for thinner than it is
    day = days[CONFIG["days"][0]]
    low = one["ways"]["all"]["middle"] / 1e4
    extra = np.log(day.air.print.kept([plant["gas"]])[0])
    made = np.stack([np.asarray(day.air(0.0, low)) + v for v in (0.0, extra)])
    w = np.median(day.weight, 0)[None].repeat(2, 0)
    rest, rich = day.read(True, TERMS, made, w)["gas"]
    save(
        "together",
        dict(
            nm=days[CONFIG["days"][0]].air.nm.tolist(),
            shapes=shapes(days[CONFIG["days"][0]].air.nm, TERMS).T.tolist(),
            days=out,
            same=pairs,
            thinner=float(rich - rest),
            left_alike=float(np.corrcoef(one["left"], two["left"])[0, 1]),
            era5=json.loads((HERE / "data/era5.json").read_text()),
        ),
    )
