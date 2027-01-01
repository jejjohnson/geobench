"""A smooth random field under a noisy map: its best guess, samples of it, and the
region that lies above a level as a whole. Everything is done wave by wave (FFT), for
which a square map is wrapped round."""

import numpy as np


def waves(shape):
    """The wavenumber of each wave of a map, in turns a pixel."""
    return np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij"))


def matern(shape, sd, ell):
    """The variance that a Matérn-3/2 field gives to each wave, (rows, columns); their
    mean is sd**2. `ell` is in pixels."""
    power = (3 / ell**2 + (2 * np.pi * waves(shape)) ** 2) ** -2.5
    return sd**2 * power / power.mean()


def binned(map_, groups=12):
    """The variance of each wave of a map, averaged over rings of the same wavenumber,
    for the noise."""
    power = np.abs(np.fft.fft2(map_)) ** 2 / map_.size
    k = waves(map_.shape)
    ring = np.minimum((k / k.max() * groups).astype(int), groups - 1)
    return (np.bincount(ring.ravel(), power.ravel()) / np.bincount(ring.ravel()))[ring]


class Field:
    """A field with a power for each wave, seen through noise that has one too."""

    def __init__(self, map_, signal, noise):
        self.shape, self.signal, self.noise = map_.shape, signal, noise
        self.keep = signal / (signal + noise)
        self.mean = self.best(map_)
        self.sd = float(np.sqrt((signal * (1 - self.keep)).mean()))

    def best(self, map_):
        return np.fft.ifft2(self.keep * np.fft.fft2(map_)).real

    def samples(self, rng, count):
        """Fields that agree with the map (Matheron's rule): draw a field and a noisy map
        of it, and add what the guess missed."""
        for _ in range(count):
            draw = lambda p: np.fft.ifft2(np.sqrt(p) * np.fft.fft2(rng.normal(size=self.shape))).real
            z = draw(self.signal)
            yield self.mean + z - self.best(z + draw(self.noise))

    def log_likelihood(self, map_):
        total = self.signal + self.noise
        power = np.abs(np.fft.fft2(map_)) ** 2 / map_.size
        return float(-0.5 * (np.log(total) + power / total).sum())


def region(draws, mean, sd, level):
    """For each pixel, the chance that it and all pixels that are surer than it lie above
    the level together (Bolin and Lindgren), from samples (many, rows, columns). The
    pixels with at least 0.95 are the 95 % excursion set."""
    order = np.argsort(-(mean - level).ravel())  # the surest first; one sd for all
    above = (draws.reshape(len(draws), -1)[:, order] > level)
    together = np.logical_and.accumulate(above, 1).mean(0)
    out = np.zeros(mean.size)
    out[order] = together
    return out.reshape(mean.shape)
