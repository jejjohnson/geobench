"""Tutorial 14.3: a city that is made up, surface by surface, under the full light model; and a judge who has to tell it from the real one."""

import numpy as np
from ground import linear, load, patterns, read_gas, spread
from light import Light, save
from scene import read_scene
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from surfaces import Simulator, library

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def judged(real, made, half):
    """How often a judge picks the made-up pixel out of a pair, 0.5 for a coin. Learns in one half of the scene and is asked in the other."""
    c = CONFIG["judge"]
    x, label = np.concatenate([real, made]), np.repeat([0, 1], len(real))
    half = np.tile(half, 2)
    mean, p, size = patterns(real[half[: len(real)]], c["patterns"])
    z = (x - mean) @ p / np.sqrt(size)
    out = {}
    for name, judge in {
        "trees": HistGradientBoostingClassifier(max_iter=c["most"], learning_rate=c["rate"], max_leaf_nodes=c["leaves"], random_state=0),
        "gaussians": QuadraticDiscriminantAnalysis(reg_param=c["even"]),
    }.items():
        judge.fit(z[half], label[half])
        out[name] = float(roc_auc_score(label[~half], judge.predict_proba(z[~half])[:, 1]))
    return out


def missed(g, model, z, water):
    """What the simulator misses in the bands of methane, (rows, columns, bands)."""
    out = np.full((*g.good.shape, g.feels.sum()), np.nan)
    out[g.good] = model(z, water)[:, model.feels]
    return out


if __name__ == "__main__":
    g = load(CONFIG["scene"])
    rng = np.random.default_rng(CONFIG["draws"])
    model = Simulator(g)
    z, water = model.fit(g.ln[g.good], g.noise[g.good])
    known = g.ln[g.good][:, model.bands]  # the real pixels, in the bands of the light model
    fitted = model(z, water)
    error = known - fitted
    column = np.nonzero(g.good)[1]

    # the camera's errors: one number a band, or one a band and detector column
    band = error.mean(0)
    camera = np.zeros_like(error)
    for c in np.unique(column):
        camera[column == c] = error[column == c].mean(0)
    noise = g.noise[g.good][:, model.bands]
    left = error - camera
    more = np.cov(left.T) - np.diag((noise**2).mean(0))
    values, vectors = np.linalg.eigh(more)
    root = vectors * np.sqrt(np.maximum(values, 0))
    draw = rng.normal(size=error.shape)

    spectra = library(model.nm)
    spectra = spectra - spectra.mean(1, keepdims=True)  # any surface, as bright as the pixel
    surface = known - model.sun - model.air(water)
    anything = model.sun + model.air(water) + surface[:, model.know].mean(1, keepdims=True) + spectra[rng.integers(0, len(spectra), len(known))]
    steps = {
        "any surface": anything,
        "the right surface": fitted,
        "the camera's errors": fitted + camera,
        "the noise": fitted + camera + noise * draw,
        "what is left over": fitted + camera + noise * draw + rng.normal(size=error.shape) @ root.T,
    }
    half = np.nonzero(g.good)[0] % 40 < 20
    judge, faked = {}, {}
    for name, made in steps.items():
        judge[name] = judged(known, made, half)
        judge[name]["miss"] = float(np.sqrt(((made - known)[:, model.feels] ** 2).mean()))
        print(name, judge[name], flush=True)

    # does a gas reader fare as well in the made-up scene?
    def false(pixels):
        """The gas that is read in a scene without a leak."""
        full = np.full((*g.good.shape, len(model.nm)), np.nan)
        full[g.good] = pixels
        x, y = full[..., model.know], full[..., model.feels]
        guess = g.even(g.hide(linear(CONFIG["judge"]["patterns"]), x=x, y=y), y=y)
        e = (y - guess)[g.good]
        gas, _ = read_gas(g, e, np.cov(e.T))
        return dict(sd=float(gas.std()), middle=spread(gas), far=float(np.quantile(np.abs(gas), 0.999)))

    faked = {n: false(p) for n, p in {"real": known, **steps}.items()}
    print(faked)

    # the camera's errors, learned somewhere else
    h = load(CONFIG["elsewhere"])
    there = Simulator(h)
    zh, wh = there.fit(h.ln[h.good], h.noise[h.good])
    away = (h.ln[h.good][:, there.bands] - there(zh, wh)).mean(0)
    rms = lambda e: float(np.sqrt((e[:, model.feels] ** 2).mean()))
    carried = dict(raw=rms(error), own=rms(error - band), columns=rms(left), away=rms(error - away))
    print("camera", carried)

    # wrong angles and wrong water
    s = read_scene(CONFIG["scene"])
    sun, view = (float(s[k].mean()) for k in ("sun_zenith", "sensor_zenith"))
    wrong = {}
    for name, how in CONFIG["tries"].items():
        other = Simulator(g)
        if "sun" in how:
            other.light = Light.compute(s.wavelength.values, s.width.values, sun + how["sun"], view)
        w = np.full(len(water), how["water"]) if "water" in how else water
        change = other.air(w) - model.air(water)
        e = error - change
        gas, _ = read_gas(g, (e - e[:, model.know].mean(1, keepdims=True))[:, model.feels][:100], np.cov(left[:, model.feels].T))
        wrong[name] = dict(change=change[:, model.feels].mean(0).tolist(), most=float(np.abs(change[:, model.feels].mean(0)).max()), mean=float(change[:, model.feels].mean()))
        print(name, wrong[name]["mean"], wrong[name]["most"])

    # is it the water between its lines?
    bare = Simulator(g)
    bare.light = Light.compute(s.wavelength.values, s.width.values, sun, view, between=0.0)
    without = (known - bare(*bare.fit(g.ln[g.good], g.noise[g.good]))).mean(0)
    at = [int(np.argmin(np.abs(model.nm - v))) for v in CONFIG["ask"]]
    print("no water between the lines", band[at], without[at])

    # how much to believe the light model
    believed = []
    for trust in CONFIG["trust"]:
        e = known - model(*model.fit(g.ln[g.good], g.noise[g.good], trust))
        believed.append([trust, rms(e), rms(e - e.mean(0)), float(np.sqrt((e[:, model.know] ** 2).mean()))])
    print("trust", believed)

    # three pixels to look at, dark, middle and bright
    level = known[:, model.feels].mean(1)
    order = np.argsort(level)
    shown = [int(order[int(q * len(order))]) for q in (0.05, 0.5, 0.95)]
    rows, columns = np.nonzero(g.good)
    save("simulate", dict(
        nm=model.nm.tolist(), know=model.know.tolist(), feels=model.feels.tolist(),
        judge=judge, faked=faked, camera=carried, band=band.tolist(), away=away.tolist(), without=without.tolist(), believed=believed, wrong=wrong,
        water=np.quantile(water, [0.05, 0.5, 0.95]).tolist(), noise=float(np.sqrt((noise[:, model.feels] ** 2).mean())),
        library=len(spectra), pixels=len(known),
        pixel=[dict(row=int(rows[i]), column=int(columns[i]), real=known[i].tolist(), surface=(model.mean + z[i] @ model.p.T).tolist(), air=(model.air(water[i]) + 0).ravel().tolist(), steps={n: m[i].tolist() for n, m in steps.items()}) for i in shown],
        sun=model.sun.tolist(),
    ))
    at = [int(np.argmin(np.abs(model.nm - v))) for v in (1600.0, 2100.0, 2250.0)]
    lo, hi = np.percentile(known[:, at], [1, 99], axis=0)
    pictures = {}
    for name, made in {"real": known, **steps}.items():
        full = np.zeros((*g.good.shape, 3))
        full[g.good] = np.clip((made[:, at] - lo) / (hi - lo), 0, 1)
        pictures[name.replace(" ", "_").replace("'", "")] = full.astype("f4")
    np.savez_compressed("fits/simulate.npz", good=g.good, **pictures)
