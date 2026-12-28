"""Places on the globe as points and on flat maps."""

from __future__ import annotations

import numpy as np

from geobench.tutorials.globe import equal_area_map, local_map, on_globe


def test_on_globe_gives_great_circle_angles() -> None:
    points = on_globe(np.array([0.0, 0.0, 60.0]), np.array([0.0, 90.0, 0.0]))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1)
    angles = np.degrees(np.arccos(points @ points[0]))
    np.testing.assert_allclose(angles, [0, 90, 60], atol=1e-6)
    assert on_globe(np.zeros((2, 3)), np.zeros((2, 3))).shape == (2, 3, 3)


def test_equal_area_map_keeps_areas() -> None:
    # the determinant of the map's slope is the area of a cell, R² cos φ
    centre, step = (40.0, -30.0), 1e-3
    for latitude, longitude in [(40.0, -30.0), (60.0, 10.0), (5.0, -80.0)]:
        lat = latitude + step * np.array([1, -1, 0, 0])
        lon = longitude + step * np.array([0, 0, 1, -1])
        x = equal_area_map(lat, lon, centre)
        north, east = (x[0] - x[1]), (x[2] - x[3])
        area = abs(north[0] * east[1] - north[1] * east[0]) / np.radians(2 * step) ** 2
        np.testing.assert_allclose(
            area, 6371.0**2 * np.cos(np.radians(latitude)), rtol=1e-6
        )


def test_equal_area_map_starts_at_its_centre() -> None:
    place = equal_area_map(np.array([40.0]), np.array([-30.0]), (40.0, -30.0))
    np.testing.assert_allclose(place, 0, atol=1e-9)


def test_local_map_agrees_with_the_equal_area_map_nearby() -> None:
    lat, lon = np.array([40.2, 39.9]), np.array([-30.1, -29.8])
    centre = (40.0, -30.0)
    near = local_map(lat, lon, centre)
    np.testing.assert_allclose(near, equal_area_map(lat, lon, centre), atol=0.1)
    np.testing.assert_allclose(local_map(lat, lon, centre, 60.0) / near, 60 / 111.2)
