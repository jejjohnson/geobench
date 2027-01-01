"""Leaks of our own in real scenes of Tanager-1: who is found, in what wind, over what
ground and under what Sun."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-learned-detectors"))  # chapter 16

from grounds import HUNT, SCENES, Ground
from hunt import Fingerprint, Scene, finds, line_for, read_scene, weigh
from trials import Places, ragged_shape


CONFIG = read_settings(__file__)


class Filter:
    """The matched filter of chapter 12, learned from a scene as it is, and its line
    that leaves ten false finds. What is put in later doesn't change it: a scene has one
    leak or two, not the 24 that we put in at once."""

    def __init__(self, scene):
        clean = scene.clean
        self.zero = scene.ln.mean(0, where=clean[..., None])
        left = scene.ln - self.zero
        self.mean = left[clean].mean(0)
        self.weights, self.noise = weigh(np.cov(left[clean].T), scene.faint)
        self.empty = self(scene.ln)
        self.line = line_for(self.empty, clean, HUNT["wrong"])
        self.old = finds(self.empty, self.line, clean)[0]

    def __call__(self, ln):
        return (ln - self.zero - self.mean) @ self.weights / self.noise


def trial(scene, filter_, wind, rng, shape=ragged_shape):
    """One layout of leaks, each of a rate of its own: a row for each."""
    line, old = filter_.line, filter_.old
    leaks = Places(scene, shape(scene, wind), rng, CONFIG["each"])
    low, high = np.log(CONFIG["rates"])
    rate = np.exp(rng.uniform(low, high, leaks.count))
    gas = leaks.gas * np.r_[0, rate][leaks.names]
    after = filter_(scene.ln + scene.darker(gas))
    new = finds(after, line, scene.clean)[0] & ~old
    found = np.isin(np.arange(leaks.count) + 1, leaks.names[new])
    rows = []
    for k in range(leaks.count):
        under = leaks.names == k + 1
        rows.append(
            dict(
                rate=rate[k],
                wind=wind,
                seen=int(found[k]),
                light=float(np.exp(scene.ln[under].mean())),
                clutter=float(filter_.empty[under].std()),
                pixels=int(under.sum()),
            )
        )
    return rows


def sun_of(scene):
    """Degrees from the zenith."""
    return float(np.rad2deg(np.arccos(scene.print.angles.mu0)))


def through(print_):
    """The light that comes through the whole air, in each channel."""
    depth = np.asarray(print_.table(print_.air)).sum(0)
    return print_.bands(print_.sunlight * np.exp(-print_.path * depth))


def over(name):
    """All the leaks of one scene, in many winds."""
    scene = Ground(name)
    filter_ = Filter(scene)
    out = []
    seed = [CONFIG["seed"], list(SCENES).index(name)]
    low, high = np.log(CONFIG["wind"])
    for s in np.random.SeedSequence(seed).spawn(CONFIG["layouts"]):
        rng = np.random.default_rng(s)
        out += trial(scene, filter_, float(np.exp(rng.uniform(low, high))), rng)
    about = dict(
        scene=name,
        kind=SCENES[name]["kind"],
        sun=sun_of(scene),
        noise=filter_.noise,
        line=filter_.line,
    )
    return pd.DataFrame(out).assign(**about)


def lower(name, angle):
    """A scene of chapter 12 with the Sun lower than it was. The ground gets less light,
    by the cosine of the angle, and the light has more air to cross. The instrument's
    noise, whose variance is a + b L, is filled up to what it would be at that light."""
    rule = CONFIG["sun"]
    scene, data = Scene(name), read_scene(name, *HUNT["window"])
    was = sun_of(scene)
    if angle:
        view = float(np.rad2deg(np.arccos(scene.print.angles.mu)))
        new = Fingerprint(scene.nm, data.width.values, angle, view)
        less = through(new) / through(scene.print)
        less = less * np.cos(np.deg2rad(angle)) / np.cos(np.deg2rad(was))
        light = np.exp(scene.ln)
        constant, slope = scene.parts
        extra = constant * (1 - less**2) + slope * light * less * (1 - less)
        rng = np.random.default_rng([rule["seed"], int(angle)])
        light = light * less + rng.normal(size=light.shape) * np.sqrt(extra)
        scene.ln = np.log(np.maximum(light, HUNT["darkest"]))
        scene.print, scene.faint = new, new.faint()
        scene.kept = np.log(new.kept(scene.gas))
    filter_ = Filter(scene)
    out = []
    # the same leaks under every Sun
    for s in np.random.SeedSequence(rule["seed"]).spawn(rule["layouts"]):
        out += trial(scene, filter_, rule["wind"], np.random.default_rng(s))
    return pd.DataFrame(out).assign(
        scene=name,
        sun=angle or was,
        was=was,
        path=scene.print.path,
        noise=filter_.noise,
        line=filter_.line,
    )


def job(what, *task):
    """One scene, as a dictionary."""
    return dict(task=task, table=(over if what == "over" else lower)(*task).to_dict())


if __name__ == "__main__":
    import make_implants  # so that the other processes find the job

    names = [k for k, v in SCENES.items() if v["kind"] in CONFIG["kinds"]]
    rule = CONFIG["sun"]
    low = [("lower", s, a) for s in rule["scenes"] for a in rule["angles"]]
    both = run_jobs(
        make_implants.job,
        [*low, *[("over", n) for n in names]],
        cores=CONFIG["workers"],
    )
    tables = [pd.DataFrame(b["table"]) for b in both]
    (HERE / "implants").mkdir(exist_ok=True)
    for name, some in (("suns", tables[: len(low)]), ("grounds", tables[len(low) :])):
        pd.concat(some).round(4).to_csv(HERE / f"implants/{name}.csv", index=False)
