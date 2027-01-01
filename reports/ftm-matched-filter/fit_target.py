"""Tutorial 12.2: methane's fingerprint for this Sun and this air, what a wrong one
costs, and what to do when the plume is so rich that the fingerprint bends."""

import numpy as np
from ground import Desert, learn, noise_of, save, score
from radtrax.atmosphere import ViewingGeometry
from radtrax.retrieval.matched_filter import score_std
from scipy.ndimage import binary_dilation
from target import Fingerprint

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def reads(wrong, right, operator):
    """A filter that is made for one target and meets another: what it reads of 1 ppm m,
    and its noise over that of the right filter once the reading is put right."""
    covariance = np.asarray(operator.as_matrix())
    w = np.linalg.solve(covariance, wrong)
    noise = noise_of(w, covariance, right)
    return float(w @ right / (w @ wrong)), noise / float(score_std(operator, right))


if __name__ == "__main__":
    d = Desert()
    rng = np.random.default_rng(CONFIG["seed"])
    ground = d.light[d.clean]
    a = d.faint
    ways = {}
    for name, view in (("light", lambda y: y), ("log", np.log)):
        mean, operator = learn(view(ground))
        target = mean * a if name == "light" else a
        scores, noise = score(view(d.light), mean, operator, target)
        ways[name] = dict(
            view=view,
            mean=mean,
            operator=operator,
            covariance=np.asarray(operator.as_matrix()),
            target=target,
            scores=scores,
            noise=noise,
        )
    log = ways["log"]

    # the fingerprint under other Suns and other air
    other = lambda sun=d.angles[0], view=d.angles[1], nm=d.nm, width=d.width, **air: (
        Fingerprint(nm, width, sun, view, **air).faint()
    )
    suns = {str(int(s)): other(sun=s) for s in CONFIG["suns"]}
    path = [
        float(ViewingGeometry.from_angles(s, d.angles[1]).air_mass())
        for s in CONFIG["suns"]
    ]
    water = {str(w): other(water=w) for w in CONFIG["water"] if w != 1.0}
    wrong = {
        "the Sun straight up": suns["0"],
        "half of the water": water["0.5"],
        "twice the water": water["2.0"],
        "no methane in the air yet": other(methane=CONFIG["trace"]),
        "a place at 1,900 m": other(pressure=CONFIG["height"]),
        **{f"channels {s:+.1f} nm": other(nm=d.nm + s) for s in CONFIG["shifts"]},
        **{
            f"channels {t:.1f} times as wide": other(width=d.width * t)
            for t in CONFIG["widths"]
        },
    }
    cost = {n: reads(t, a, log["operator"]) for n, t in wrong.items()}
    # a target that forgets the colour of the ground and of the sunlight
    flat = reads(
        a * ways["light"]["mean"].mean(),
        ways["light"]["target"],
        ways["light"]["operator"],
    )

    # known gas, faint to rich, in clean pixels
    x = np.geomspace(*CONFIG["amounts"][:2], CONFIG["amounts"][2])
    kept = d.print.kept(x)  # (amounts, channels)
    into = ground[rng.choice(len(ground), CONFIG["into"], replace=False)]
    curves = {}
    for name, way in ways.items():
        weights = np.linalg.solve(way["covariance"], way["target"])
        weights = weights / (weights @ way["target"])
        curves[name] = [
            float(((way["view"](into * k) - way["view"](into)) @ weights).mean())
            for k in kept
        ]
    for step in CONFIG["steps"]:
        t = np.log(d.print.kept([step])[0]) / step
        w = np.linalg.solve(log["covariance"], t)
        w = w / (w @ t)
        curves[str(int(step))] = (np.log(kept) @ w).tolist()
    made = {
        str(int(s)): float(score_std(log["operator"], np.log(d.print.kept([s])[0]) / s))
        for s in CONFIG["steps"]
    }

    # bright and dark ground with the same gas
    b = CONFIG["bright"]
    some = ground[rng.choice(len(ground), b["into"], replace=False)]
    level = some.mean(1) / ground.mean()
    k = d.print.kept([b["amount"]])[0]
    groups = np.array_split(np.argsort(level), b["bins"])
    bright = {"level": [float(level[g].mean()) for g in groups]}
    for name, way in ways.items():
        weights = np.linalg.solve(way["covariance"], way["target"])
        weights = weights / (weights @ way["target"])
        gain = (way["view"](some * k) - way["view"](some)) @ weights
        empty = (way["view"](some) - way["mean"]) @ weights
        bright[name] = dict(
            gas=[float(gain[g].mean()) for g in groups],
            empty=[float(empty[g].mean()) for g in groups],
            noise=[float(empty[g].std()) for g in groups],
        )

    # the fingerprint as the satellite saw it: rich pixels over clean ones of the same
    # column that are most like them where methane is weak
    seen = CONFIG["seen"]
    rich = log["scores"] > seen["above"] * log["noise"]
    ln, calm = np.log(d.light), d.nm < seen["calm"]

    def against_twins(chosen):
        """What chosen pixels send over clean ground like them, in the logarithm."""
        ratio = []
        for row, column in zip(*np.where(chosen), strict=True):
            pixel = ln[row, column]
            rows = np.flatnonzero(d.clean[:, column])
            twins = ln[rows[rows != row], column]
            apart = twins[:, calm] - pixel[calm]
            level = apart.mean(1, keepdims=True)
            like = np.argsort(((apart - level) ** 2).sum(1))[: seen["twins"]]
            ratio.append(pixel - (twins - level)[like].mean(0))
        return np.mean(ratio, 0)

    ratio = against_twins(rich)
    near, far = (binary_dilation(rich, iterations=k) for k in CONFIG["ring"])
    beside = far & ~near & d.clean
    u = (d.nm - d.nm.mean()) / np.ptp(d.nm)
    smooth = np.stack([u**p for p in range(seen["degree"] + 1)], 1)
    rest = lambda v: v - smooth @ np.linalg.lstsq(smooth, v, rcond=None)[0]
    amounts = np.geomspace(*CONFIG["amounts"][:2], seen["tries"])
    table = np.log(d.print.kept(amounts))
    left = [float(np.sqrt(np.mean(rest(ratio - row) ** 2))) for row in table]
    best = int(np.argmin(left))

    # the amount of gas in the plumes that are shown, kg, by each way
    back = lambda s: np.interp(s, curves["log"], x)  # from the reading to the gas
    square = d.pixel[0] * d.pixel[1] * d.print.unit
    masses = []
    for p in d.published:
        row, column = p["row"], p["column"]
        near = np.zeros_like(rich)
        up, down, west, east = CONFIG["box"]
        near[max(row - up, 0) : row + down, max(column - west, 0) : column + east] = 1
        inner, outer = (
            (
                slice(max(row - k, 0), row + k + 1),
                slice(max(column - k, 0), column + k + 1),
            )
            for k in CONFIG["around"]
        )
        ring = np.zeros_like(rich)
        ring[outer] = 1
        ring[inner] = 0
        ring &= d.clean
        mask = near & (log["scores"] > CONFIG["line"] * log["noise"])
        masses.append(
            dict(
                name=p["name"],
                published=p["mass"],
                pixels=int(mask.sum()),
                # how bright the clean ground near the source is, average = 1
                ground=float(d.light[ring].mean() / ground.mean()),
                light=float(ways["light"]["scores"][mask].sum() * square),
                log=float(log["scores"][mask].sum() * square),
                bent=float(
                    np.where(log["scores"] > x[0], back(log["scores"]), log["scores"])[
                        mask
                    ].sum()
                    * square
                ),
                top=float(log["scores"][mask].max()) if mask.any() else 0.0,
            )
        )
    save(
        "target",
        dict(
            nm=d.nm.tolist(),
            angles=d.angles,
            faint=a.tolist(),
            unit=d.print.unit,
            suns={n: t.tolist() for n, t in suns.items()},
            path=path,
            noise={n: w["noise"] for n, w in ways.items()},
            cost=cost,
            flat=flat,
            amounts=x.tolist(),
            curves=curves,
            made=made,
            shapes={
                str(int(s)): (np.log(d.print.kept([s])[0]) / s).tolist()
                for s in CONFIG["steps"]
            },
            bright=bright,
            seen=dict(
                ratio=ratio.tolist(),
                rest=rest(ratio).tolist(),
                fitted=table[best].tolist(),
                fitted_rest=rest(table[best]).tolist(),
                amount=float(amounts[best]),
                left=left[best],
                beside=against_twins(beside).tolist(),
                beside_pixels=int(beside.sum()),
                without=float(np.sqrt(np.mean(rest(ratio) ** 2))),
                alike=float(np.corrcoef(rest(ratio), rest(table[best]))[0, 1]),
                pixels=int(rich.sum()),
                read=float(log["scores"][rich].mean()),
            ),
            masses=masses,
            crop={n: d.crop(w["scores"]).tolist() for n, w in ways.items()},
        ),
    )
