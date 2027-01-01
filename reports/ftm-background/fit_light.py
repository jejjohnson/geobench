"""What the air leaves of the light in every band of the camera, for the angles of each scene."""

import numpy as np
from light import HERE, Light
from scene import read_scene

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)

if __name__ == "__main__":
    for name in CONFIG["scenes"]:
        s = read_scene(name)
        sun, view = (float(s[k].mean()) for k in ("sun_zenith", "sensor_zenith"))
        light = Light.compute(s.wavelength.values, s.width.values, sun, view)
        np.savez_compressed(HERE / f"fits/light_{name}.npz", nm=light.nm, slant=light.slant, path=light.path, sun=light.sun, table=light.table)
        print(name, f"Sun {sun:.1f}, view {view:.1f}, air mass {light.path:.2f}")
