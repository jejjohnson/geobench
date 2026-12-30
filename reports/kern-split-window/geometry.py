"""Where a place is in the picture of a GOES satellite, after the product user guide of GOES-R, volume 5."""

import numpy as np


def places(nc, lat, lon):
    """The row and the column of a place in the picture, and how slanted the satellite looks at it (degrees)."""
    p = nc["goes_imager_projection"]
    a, b, far = (
        p.semi_major_axis,
        p.semi_minor_axis,
        p.perspective_point_height + p.semi_major_axis,
    )
    f, g = np.radians(lat), np.radians(lon - p.longitude_of_projection_origin)
    c = np.arctan((b / a) ** 2 * np.tan(f))
    r = b / np.sqrt(1 - (1 - (b / a) ** 2) * np.cos(c) ** 2)
    x, y, z = far - r * np.cos(c) * np.cos(g), -r * np.cos(c) * np.sin(g), r * np.sin(c)
    way = np.sqrt(x**2 + y**2 + z**2)
    up = np.c_[np.cos(f) * np.cos(g), np.cos(f) * np.sin(g), np.sin(f)]
    slant = np.degrees(np.arccos(np.clip((up * np.c_[x, y, -z]).sum(1) / way, -1, 1)))
    # the variables x and y are packed: a line each
    angle = [np.arcsin(-y / way), np.arctan(z / x)]
    axes = [np.asarray(nc[n][:], float) for n in "xy"]
    column, row = (
        np.round((v - s[0]) / ((s[-1] - s[0]) / (len(s) - 1)))
        for v, s in zip(angle, axes, strict=True)
    )
    return row, column, slant
