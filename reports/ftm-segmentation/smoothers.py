"""Three ways to smooth a map: two operators of geoops, and total variation from
scikit-image."""

from geoops.restore import GaussianDenoise, MedianDenoise
from skimage.restoration import denoise_tv_chambolle

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def smooth(map_, way, much):
    """A map smoothed by `gaussian` (the width in pixels), `median` (the side of its
    window) or `variation` (the weight of the edges)."""
    if way == "gaussian":
        return GaussianDenoise(sigma=much)(map_) if much else map_
    if way == "median":
        return MedianDenoise(window=much)(map_) if much > 1 else map_
    return denoise_tv_chambolle(map_, weight=much, eps=CONFIG["eps"], max_num_iter=CONFIG["steps"])
