"""Render the GeoBench assets: the icon and the two logos.

Every output is a plain SVG written next to this file. The icon shares the tile
of GeoStack and its libraries (a 120-unit rounded square, r = 26) in an
amber-to-rose gradient, a warm sibling of GeoStack's blue-to-teal and
GeoKnowledge's violet-to-teal. Its glyph is the Earth on a workbench, under a
magnifying glass: the bench's top is a ruler, so the world it holds is measured,
which is what the bench does to a method.

The logos come in a light and a dark variant for GitHub's ``<picture>`` /
``prefers-color-scheme`` switch.

Run from the repo root (any Python 3.12+, no dependencies)::

    python docs/assets/render.py
"""

from __future__ import annotations

from pathlib import Path


OUT = Path(__file__).resolve().parent

SANS = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# Amber to rose: the bench's own hue, warm beside the stack's blue and violet.
C1, C2 = "#F59E0B", "#E11D48"
INK = "#9F1239"
ACCENT = {"light": "#E11D48", "dark": "#FDA4AF"}
TEXT = {"light": "#1F2937", "dark": "#E5E7EB"}
W = "#FFFFFF"

# The benchtop's height in the 128-unit tile.
TOP = 82


def glyph_globe(cx: float, cy: float, r: float) -> str:
    """A white globe with a meridian, the equator and two parallels in rose."""
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{W}" fill-opacity="0.95"/>'
        f'<ellipse cx="{cx}" cy="{cy}" rx="{r * 0.42:.1f}" ry="{r}" fill="none"'
        f' stroke="{C2}" stroke-width="2.5" stroke-opacity="0.5"/>'
        f'<line x1="{cx - r}" y1="{cy}" x2="{cx + r}" y2="{cy}" stroke="{C2}"'
        ' stroke-width="2.5" stroke-opacity="0.5"/>'
        f'<path d="M{cx - r * 0.87:.1f} {cy - r * 0.5:.1f} H{cx + r * 0.87:.1f}'
        f' M{cx - r * 0.87:.1f} {cy + r * 0.5:.1f} H{cx + r * 0.87:.1f}"'
        f' stroke="{C2}" stroke-width="2.5" stroke-opacity="0.5"/>'
    )


def glyph_bench(x0: int = 14, x1: int = 114) -> str:
    """A workbench whose top is a ruler: ticks along it, two legs, a stretcher."""
    top = f'<rect x="{x0}" y="{TOP}" width="{x1 - x0}" height="12" rx="4" fill="{W}"/>'
    ticks = "".join(
        f'<line x1="{x}" y1="{TOP}" x2="{x}" y2="{TOP + (5 if i % 2 else 8)}"'
        f' stroke="{INK}" stroke-width="2"/>'
        for i, x in enumerate(range(x0 + 8, x1 - 4, 8))
    )
    legs = (
        f'<rect x="{x0 + 8}" y="{TOP + 12}" width="9" height="{100 - TOP}"'
        f' rx="2.5" fill="{W}" fill-opacity="0.85"/>'
        f'<rect x="{x1 - 17}" y="{TOP + 12}" width="9" height="{100 - TOP}"'
        f' rx="2.5" fill="{W}" fill-opacity="0.85"/>'
        f'<rect x="{x0 + 17}" y="{TOP + 22}" width="{x1 - x0 - 34}" height="5"'
        f' rx="2" fill="{W}" fill-opacity="0.5"/>'
    )
    return top + ticks + legs


def glyph_magnifier() -> str:
    """A magnifying glass over the globe's upper right, its handle in ink."""
    return (
        f'<circle cx="80" cy="44" r="17" fill="{W}" fill-opacity="0.35"'
        f' stroke="{W}" stroke-width="5.5"/>'
        f'<line x1="92" y1="56" x2="108" y2="72" stroke="{INK}" stroke-width="8"'
        ' stroke-linecap="round"/>'
        f'<path d="M71 36 A12 12 0 0 1 80 32" fill="none" stroke="{W}"'
        ' stroke-width="3" stroke-linecap="round"/>'
    )


def tile(gid: str, x: float = 0, y: float = 0, size: float = 128) -> str:
    """The gradient tile with the bench glyph, at (x, y), ``size`` wide."""
    s = size / 128
    return (
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{C1}"/><stop offset="1" stop-color="{C2}"/>'
        "</linearGradient></defs>"
        f'<g transform="translate({x} {y}) scale({s:g})">'
        f'<rect x="4" y="4" width="120" height="120" rx="26" fill="url(#{gid})"/>'
        f"{glyph_bench()}{glyph_globe(54, 58, 22)}{glyph_magnifier()}</g>"
    )


def svg(width: int, height: int, label: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}" role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n{body}\n</svg>\n"
    )


def write_icon() -> None:
    (OUT / "icon.svg").write_text(svg(128, 128, "GeoBench", tile("ic")))


def write_logos() -> None:
    for mode in ("light", "dark"):
        body = tile(f"logo-{mode}", x=6, y=6) + (
            f'<text x="154" y="92" font-family="{SANS}" font-size="72"'
            f' font-weight="700" letter-spacing="-1.5" fill="{TEXT[mode]}">'
            f'Geo<tspan fill="{ACCENT[mode]}">Bench</tspan></text>'
        )
        (OUT / f"logo-{mode}.svg").write_text(svg(560, 140, "GeoBench", body))


if __name__ == "__main__":
    write_icon()
    write_logos()
