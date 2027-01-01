"""Tutorial 12.1: three ways to add up the channels of a pixel, on a desert with leaking
oil wells, and what each of them hears when nothing leaks."""

import numpy as np
from ground import Desert, learn, noise_of, save, score, without_levels

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one_by_one(covariance, target):
    """Channels added one at a time, each time the one that helps most."""
    chosen, noise = [], []
    while len(chosen) < len(target):
        best = []
        for c in set(range(len(target))) - set(chosen):
            i = [*chosen, c]
            part = target[i] @ np.linalg.solve(covariance[np.ix_(i, i)], target[i])
            best.append((float(part**-0.5), c))
        value, c = min(best)
        chosen.append(c)
        noise.append(value)
    return chosen, noise


if __name__ == "__main__":
    d = Desert()
    rng = np.random.default_rng(CONFIG["seed"])
    ground = d.light[d.clean]
    mean, operator = learn(ground)
    covariance = np.asarray(operator.as_matrix())
    target = mean * d.faint  # mW m-2 nm-1 sr-1 per ppm m
    scores, expected = score(d.light, mean, operator, target)

    # three sets of weights, each scaled so that 1 ppm m reads as 1
    filter_ = np.linalg.solve(covariance, target)
    single = int(np.argmax(np.abs(target) / np.sqrt(np.diag(covariance))))
    ways = {
        "one channel": np.eye(len(target))[single],
        "the fingerprint": target,
        "the matched filter": filter_,
    }
    ways = {n: w / (w @ target) for n, w in ways.items()}
    maps = {n: (d.light - mean) @ w for n, w in ways.items()}
    apart = np.abs(maps["the matched filter"] - scores).max()
    if not apart < 1e-6:
        raise ValueError(f"radtrax and the formula differ by {apart} ppm m")
    chosen, falling = one_by_one(covariance, target)

    # the richest pixel of a plume, and clean ground as bright as it
    show = CONFIG["shown"]
    source = next(p for p in d.published if p["name"] == show["plume"])
    rows, columns = (
        slice(max(source[k] - show["near"], 0), source[k] + show["near"])
        for k in ("row", "column")
    )
    near = scores[rows, columns]
    r, c = np.unravel_index(near.argmax(), near.shape)
    r, c = int(r + rows.start), int(c + columns.start)
    pixel = d.light[r, c]
    calm = np.abs(d.faint) < np.quantile(np.abs(d.faint), CONFIG["calm"])
    like = np.argsort(np.abs(ground[:, calm].mean(1) - pixel[calm].mean()))
    twins = ground[like[: CONFIG["around"]]]

    # known gas in clean pixels: does it come back?
    into = rng.choice(len(ground), CONFIG["into"], replace=False)
    back = {}
    for x in CONFIG["known"]:
        read = (ground[into] * (1 + x * d.faint) - mean) @ ways["the matched filter"]
        back[str(int(x))] = [float(read.mean()), float(read.std())]

    # two channels: the pair that hears best
    pair = min(
        (
            (
                float(
                    (target[i] @ np.linalg.solve(covariance[np.ix_(i, i)], target[i]))
                    ** -0.5
                ),
                i,
            )
            for i in ([a, b] for a in range(len(target)) for b in range(a))
        )
    )[1]
    pair = sorted(pair)
    dots = ground[rng.choice(len(ground), CONFIG["dots"], replace=False)][:, pair]
    rich = d.light[scores > CONFIG["plume_dots"] * expected][:, pair]
    small = covariance[np.ix_(pair, pair)]

    # what the matched filter loses when every detector column gets its own zero
    level = float(without_levels(scores, d.clean)[d.clean].std())

    share = lambda w: float(np.sqrt(np.sum((w * d.noise) ** 2)))
    save(
        "matched_filter",
        dict(
            nm=d.nm.tolist(),
            mean=mean.tolist(),
            spread=np.sqrt(np.diag(covariance)).tolist(),
            faint=d.faint.tolist(),
            noise=d.noise.tolist(),
            angles=d.angles,
            pixel_size=d.pixel,
            pixels=int(d.clean.size),
            clean=int(d.clean.sum()),
            expected=expected,
            level=level,
            stripes=float(np.sqrt(scores[d.clean].std() ** 2 - level**2)),
            heard={
                n: dict(
                    noise=noise_of(w, covariance, target),
                    instrument=share(w),
                    weights=w.tolist(),
                )
                for n, w in ways.items()
            },
            single=single,
            chosen=chosen,
            falling=falling,
            back=back,
            shown=dict(
                row=r,
                column=c,
                light=pixel.tolist(),
                like=twins.mean(0).tolist(),
                like_spread=twins.std(0).tolist(),
                reads={n: float(m[r, c]) for n, m in maps.items()},
            ),
            pair=dict(
                channels=pair,
                covariance=small.tolist(),
                target=target[pair].tolist(),
                mean=mean[pair].tolist(),
                dots=(dots - mean[pair]).tolist(),
                rich=(rich - mean[pair]).tolist(),
                correlation=float(small[0, 1] / np.sqrt(small[0, 0] * small[1, 1])),
            ),
            brightness=float(np.linalg.eigvalsh(covariance)[-1] / np.trace(covariance)),
            crop={n: d.crop(m).tolist() for n, m in maps.items()},
            published=d.published,
        ),
    )
