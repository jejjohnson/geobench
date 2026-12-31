"""Tutorial 24.5: the simple forecast. The published law of aftershocks, whose numbers are drawn from older sequences and then drawn again with the quakes that have come since the shock. Writes `fits/law.json`."""

import numpy as np
from aftershocks import (
    AHEAD,
    CONFIG as SHARED,
    PUBLISHED,
    SHOCKS,
    SMALLEST,
    all_quakes,
    moments,
    quakes_after,
    usable,
    what_came,
)
from cases import save

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
MIDDLE, WIDTH = PUBLISHED


def density(q, size, times, sizes, since, now):
    """The log-density of the four numbers, [n, 4], given the quakes between two times after a shock: how many, when and how large."""
    a, b, c, p = usable(q)
    beta = b * np.log(10)
    many = quakes_after((a, b, c, p), size - SMALLEST, since, now)
    whole = quakes_after((0 * a, b, c, p), 0.0, since, now)
    when = -p[:, None] * np.log(times + c[:, None])
    says = len(times) * (np.log(many / whole) + np.log(beta))
    says += when.sum(1) - many - beta * sizes.sum()
    return says - 0.5 * (((q - MIDDLE) / WIDTH) ** 2).sum(1)


def updated(size, times, sizes, now, rng):
    """Draws of the four numbers after the quakes since a shock, and how many independent ones they are worth."""
    since = CONFIG["since"] / 24

    def numbers_of(z):
        """The four numbers from the count that they expect (its log₁₀), b, log₁₀ c and p. The quakes know the count well, and a is a difference."""
        _, b, c, p = usable(z)
        one = quakes_after((0 * b, b, c, p), size - SMALLEST, since, now)
        return np.column_stack([z[:, 0] - np.log10(one), z[:, 1:]])

    # a given the others is shifted by the count, so the density needs no factor
    middle = np.append(np.log10(len(times) + 1), MIDDLE[1:])
    width = np.append(1 / np.log(10) / np.sqrt(len(times) + 1), WIDTH[1:])
    draws, worth = weighted_draws(
        lambda z: density(numbers_of(z), size, times, sizes, since, now),
        middle,
        np.diag(width**2),
        rng,
        proposed=CONFIG["proposed"],
        kept=CONFIG["futures"],
    )
    return numbers_of(draws), worth


def told(q, size, now, rng):
    chosen, end = usable(q), now + AHEAD
    count = rng.poisson(np.minimum(quakes_after(chosen, size - SHARED["counted"], now, end), 1e6))
    return dict(
        count=count,
        range=np.quantile(count, SHARED["range"], method="nearest").tolist(),
        strong=[
            float(-np.expm1(-quakes_after(chosen, size - m, now, end)).mean())
            for m in SHARED["strong"]
        ],
    )


def shown(forecast):
    return {k: v for k, v in forecast.items() if k != "count"}


if __name__ == "__main__":
    rng, record = np.random.default_rng(CONFIG["seed"]), all_quakes()
    older = rng.normal(MIDDLE, WIDTH, (CONFIG["futures"], 4))
    rows = []
    for name, hours in moments():
        if hours <= CONFIG["since"]:
            continue
        start, now = SHOCKS[name], hours / 24
        size = float(record.size[np.abs(record.time - start).argmin()] + SMALLEST)
        seen = record.between(start + CONFIG["since"] / 24, start + now)
        draws, worth = updated(size, seen.time - start, seen.size, now, rng)
        row = dict(shock=name, hours=hours, read=len(seen.time), worth=worth)
        row["came"] = what_came(record, start + now)["came"]
        rows.append(row | dict(law=shown(told(draws, size, now, rng)), borrowed=shown(told(older, size, now, rng))))
        print(rows[-1])
    save("law", moments=rows)
