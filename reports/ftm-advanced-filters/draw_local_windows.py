"""The figures of tutorial 13.3, from the saved numbers. Nothing is computed here."""

from figures import draw, fit, halves, packed, photo

from geobench.tutorials.digits import thin


FIGURES = {
    "maps": "The fields of Flevoland, read in five ways",
    "window": "A window sees part of the plume as background",
    "ways": "The leak that each way finds",
}
NAMES = {
    "one filter": "one filter",
    "a zero for each column": "one filter, a zero for each column",
    "a filter for each 1 columns": "a filter for each column",
    "a filter for each 10 columns": "a filter for every 10 columns",
    "a filter for each 50 columns": "a filter for every 50 columns",
    "window 15": "average of 15 by 15 neighbours",
    "window 31": "average of 31 by 31 neighbours",
    "window 61": "average of 61 by 61 neighbours",
    "a mean and variances from the window": "a variance per channel from 31 by 31",
    "a filter for each kind": "zeros, then a filter for each kind",
    "a filter for each kind, a mean from the window": "zeros, kinds, average of 31 by 31",
    "a filter for each kind, a zero for each kind and column": "kinds, a zero for each kind and column",
}


if __name__ == "__main__":
    f = fit("local_windows")
    windows = list(f["kept"])
    guard = [w for w in windows if len(f["kept"][w]) > 1]
    half = {n: c["half"] for n, c in f["chance"].items()}
    draw(
        "local_windows",
        "methane-local-windows",
        FIGURES,
        dict(
            photo=photo(f["photo"]),
            maps={n: packed(m, 10.0) for n, m in f["maps"].items()},
            rows=thin(halves(f["chance"], NAMES)),
            windows=[int(w) for w in windows],
            kept=thin([f["kept"][w]["0"] for w in windows]),
            guarded=thin(
                [
                    max(f["kept"][w].items(), key=lambda p: int(p[0]))[1]
                    if w in guard
                    else None
                    for w in windows
                ]
            ),
            half=thin([half[f"window {w}"] for w in windows]),
            half_guarded=thin([half.get(f"window {w} with a guard") for w in windows]),
            zeros=thin(half["a zero for each column"]),
        ),
    )
