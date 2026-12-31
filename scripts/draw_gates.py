"""Draw the two figures of ``docs/design/mapping_gates.md``.

The gains come from ``results/metrics/mapping``, and the maps of one day from the
folders of `map_altimeters.py`::

    pixi run -e mapping python scripts/draw_gates.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cyclopts
import matplotlib


matplotlib.use("Agg")

import numpy as np
import xarray as xr

from geobench.figures.standard.style import new_figure, use_style


REPOSITORY = Path(__file__).resolve().parent.parent
METRICS = REPOSITORY / "results" / "metrics" / "mapping"
MAPS = REPOSITORY / "results" / "predictions" / "mapping"
FIGURES = REPOSITORY / "docs" / "images" / "mapping_gates"

INDIAN = ("Southern Ocean, Indian", "acc_indian_2020")
PACIFIC = ("Southern Ocean, Pacific", "acc_pacific_2020")
EQUATOR = ("Equatorial Pacific", "equator_2020")
#: Each change: the label, the experiment and the two runs of every row.
CHANGES = {
    "Eddies that drift": [
        ("North Pacific gyre", "gyre_npac_2020", "still", "drift"),
        ("South Atlantic gyre", "gyre_satl_2020", "still", "drift"),
        (*INDIAN, "still", "drift"),
        (*PACIFIC, "still", "drift"),
        (*EQUATOR, "still", "drift"),
    ],
    "Waves along the equator": [(*EQUATOR, "drift", "waves")],
    "Eddies carried by the current (DYMOST)": [
        (*INDIAN, "still", "dymost"),
        (*PACIFIC, "still", "dymost"),
    ],
    "Deep current added to DYMOST": [
        (*INDIAN, "dymost", "dymost_deep"),
        (*PACIFIC, "dymost", "dymost_deep"),
    ],
    "Settings that change by place": [
        ("Blend of two settings", "natl_2020", "one", "blend"),
        ("Size from past variance", "natl_2020", "one", "sized"),
    ],
    "Gulf Stream area in joined patches": [
        ("Same settings as one solve", "natl_2020_patches", "natl_2020_one", "one"),
        ("Best method for each patch", "natl_2020_patches", "natl_2020_one", "classes"),
    ],
    "One MIOST for the area, not in patches": [
        (
            "Against the same in patches",
            "natl_2020",
            "natl_2020_patches_packets",
            "packets",
        ),
    ],
}

app = cyclopts.App()


def draw_gains(path: Path) -> None:
    """The gain of each change, with its range."""
    rows = sum(len(each) for each in CHANGES.values())
    figure, ax = new_figure(height=0.36 * rows + 1.6)
    left, y, ticks = ax.get_yaxis_transform(), 0.0, []
    for change, places in CHANGES.items():
        ax.text(-0.42, y - 0.62, change, transform=left, va="center", weight="bold")
        for place, name, first, second in places:
            table = json.loads((METRICS / f"{name}.json").read_text(encoding="utf-8"))
            found = table[second]["gain_over"][first]
            colour = "#1f6f8b" if found["chance"] >= 0.9 else "#9a9a9a"
            low, middle, high = (100 * found[key] for key in ("low", "gain", "high"))
            ax.plot([low, high], [y, y], color=colour, lw=2.5)
            ax.plot(middle, y, "o", color=colour, ms=7)
            before, after = (100 * found[f"rmse_{key}"] for key in ("before", "after"))
            told = f"{before:.2f} → {after:.2f} cm"
            ax.text(1.01, y, told, transform=left, va="center", fontsize=8.5)
            ticks.append((y, place))
            y += 1.0
        y += 1.0
    ax.axvline(0.0, color="#444444", lw=1)
    ax.set_yticks([at for at, _ in ticks], [place for _, place in ticks])
    ax.set_ylim(y - 1.4, -1.1)
    ax.set_xlabel(
        "Less error on CryoSat-2 [%]; the bar is the 5 to 95 % range over redrawn weeks"
    )
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    ax.set_title("Blue: a real gain with 90 % chance or more. Grey: not shown to help.")
    figure.savefig(path, dpi=140, bbox_inches="tight")


def draw_join(path: Path, day: str) -> None:
    """Joined patches, one solve, and their difference, on a day of the summer."""
    folder = MAPS / "natl_2020_patches" / "packets"
    area = {"lat": slice(28, 42), "lon": slice(290, 306)}
    joined = xr.open_dataset(folder / "summer.nc")["sla"].sel(time=day).squeeze()
    joined = joined.sel(area).load()
    whole = xr.open_dataset(MAPS / "natl_2020" / "packets" / "summer.nc")["sla"]
    whole = whole.sel(time=day).squeeze().interp(lat=joined.lat, lon=joined.lon)
    patches = xr.zeros_like(joined)
    for file in (folder / "patches" / "summer").glob("*.nc"):
        with xr.open_dataset(file) as patch:
            inside = [
                (joined[name] > patch[name].values.min() - 0.01)
                & (joined[name] < patch[name].values.max() + 0.01)
                for name in ("lat", "lon")
            ]
        patches = patches + (inside[0] & inside[1])
    land = xr.open_dataset(REPOSITORY / "data/processed/natl_2020_land.nc")["land"]
    land = land.astype(float).interp(lat=joined.lat, lon=joined.lon, method="nearest")

    figure, axes = new_figure(1, 3, height=3.9, sharey=True)
    level, gap = "Sea level anomaly [cm]", "Difference [cm]"
    panels = [
        ("Joined patches", joined, 60, "RdBu_r", level),
        ("One solve", whole, 60, "RdBu_r", level),
        ("Joined minus whole", joined - whole, 10, "PuOr_r", gap),
    ]
    west = joined.lon - 360.0
    for ax, (title, field, most, colours, label) in zip(axes, panels, strict=True):
        values = np.where(land > 0.5, np.nan, 100 * field)
        limits = {"vmin": -most, "vmax": most, "cmap": colours}
        image = ax.pcolormesh(west, joined.lat, values, **limits)
        ax.set_facecolor("#d9d9d9")
        dashes = {"colors": "k", "linewidths": 0.7, "linestyles": "--"}
        ax.contour(west, joined.lat, patches, levels=[1.5], **dashes)
        ax.set(title=title, xlabel="Longitude [°E]")
        ax.set_aspect(1 / np.cos(np.radians(35)))
        ax.grid(False)
        bar = {"orientation": "horizontal", "shrink": 0.85, "pad": 0.2}
        figure.colorbar(image, ax=ax, label=label, **bar)
    axes[0].set_ylabel("Latitude [°N]")
    figure.savefig(path, dpi=140, bbox_inches="tight")


@app.default
def main(day: str = "2020-08-06") -> None:
    """Write both figures to ``docs/images/mapping_gates``.

    Args:
        day: The day of the maps.
    """
    use_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_gains(FIGURES / "gates_2020.png")
    draw_join(FIGURES / "join_packets.png", day)


if __name__ == "__main__":
    app()
