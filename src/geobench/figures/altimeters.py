"""Figures of sea level maps that are scored along an altimeter's passes: the maps, how
fine a scale they resolve, and the days as a video."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from jaxtyping import Float


if TYPE_CHECKING:
    from matplotlib.axes import Axes


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
#: Colours in a fixed order, told apart by colour-blind readers when drawn as lines.
SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#d6409f",
    "#8c5a3c",
    "#7a5af5",
    "#c0392b",
    "#5b8c00",
    "#1b9aaa",
    "#5b6b7f",
    "#e07a9b",
    "#191970",
    "#3d3d3d",
)
STYLE = {
    "font.size": 9,
    "axes.edgecolor": "#c4c4c4",
    "axes.labelcolor": MUTED,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def draw_resolution(
    axes: Axes,
    curves: Mapping[str, tuple[np.ndarray, np.ndarray, float]],
    colours: Mapping[str, str],
) -> None:
    """The share of the signal that maps get right at each wavelength.

    Args:
        axes: Where to draw.
        curves: For each set of maps, its wavelengths [km], the score
            S = 1 − PSD(error) / PSD(signal), and the wavelength where S is 0.5 [km].
        colours: The colour of each.
    """
    axes.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for name, (wavelength, score, resolved) in curves.items():
        colour = colours[name]
        label = f"{name}: {resolved:.0f} km"
        axes.plot(wavelength, score, color=colour, lw=2, label=label)
        axes.plot([resolved], [0.5], "o", color=colour, ms=7, mec="white", mew=1.5)
    axes.set(xscale="log", xlim=(500, 60), ylim=(0, 1))
    ticks = [500, 300, 200, 150, 100, 70]
    axes.set_xticks(ticks, [str(tick) for tick in ticks])
    axes.set_xticks([], minor=True)
    axes.set(xlabel="wavelength (km)", ylabel="share of the signal resolved")
    axes.grid(color=GRID, lw=0.6)
    axes.set_axisbelow(True)
    axes.legend(frameon=False, loc="lower left", title="resolved down to")


def longitude(value: float, _: Any = None) -> str:
    """A longitude for the ticks of an axis, such as 65°W for 295 or −65.

    Examples:
        >>> longitude(295.0), longitude(5.0)
        ('65°W', '5°E')
    """
    east = (value + 180.0) % 360.0 - 180.0
    return f"{abs(east):.0f}°{'W' if east < 0 else 'E'}"


def latitude(value: float, _: Any = None) -> str:
    """A latitude for the ticks of an axis, such as 38°N.

    Examples:
        >>> latitude(38.0), latitude(-5.0)
        ('38°N', '5°S')
    """
    return f"{abs(value):.0f}°{'S' if value < 0 else 'N'}"


def draw_level(
    axes: Axes,
    lon: Float[np.ndarray, " lon"],
    lat: Float[np.ndarray, " lat"],
    level: Float[np.ndarray, "lat lon"],
    limits: tuple[float, float],
    title: str,
    contour: float = 0.2,
) -> Any:
    """One map of sea level [m], with a contour every `contour` metres."""
    image = axes.pcolormesh(
        lon, lat, level, cmap="viridis", vmin=limits[0], vmax=limits[1], shading="auto"
    )
    steps = contour * np.arange(-8, 9)
    axes.contour(lon, lat, level, steps, colors="white", linewidths=0.5, alpha=0.6)
    axes.set_title(title)
    # a degree of longitude is shorter than one of latitude
    axes.set_aspect(1.0 / np.cos(np.radians(float(np.mean(lat)))))
    axes.set(xlim=(lon.min(), lon.max()), ylim=(lat.min(), lat.max()))
    axes.xaxis.set_major_formatter(longitude)
    axes.yaxis.set_major_formatter(latitude)
    return image


def write_video(
    path: str | Path,
    frames: Sequence[int],
    draw: Any,
    figure: Any,
    *,
    rate: int = 12,
) -> None:
    """Write a figure as an H.264 video, one frame per call of `draw`.

    Args:
        path: The `.mp4`.
        frames: What `draw` is called with, one after the other.
        draw: Changes the figure to a frame.
        figure: The matplotlib figure, on the Agg canvas; its size in pixels is even.
        rate: Frames per second.
    """
    width, height = (int(side) for side in figure.canvas.get_width_height())
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo"]
    command += ["-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(rate)]
    command += ["-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for frame in frames:
            draw(frame)
            figure.canvas.draw()
            pixels = np.asarray(figure.canvas.buffer_rgba())[..., :3]
            encoder.stdin.write(pixels.tobytes())
    if encoder.returncode:
        raise RuntimeError(f"ffmpeg stopped with {encoder.returncode} for {path}")


__all__ = [
    "SERIES",
    "STYLE",
    "draw_level",
    "draw_resolution",
    "write_video",
]
