"""Backgrounds from the neighbourhood of a pixel and from its detector column."""

import functools

import jax.numpy as jnp
import numpy as np
from grounds import kinds_of, mixture
from hunt import HERE, Judge, Scene, even, one_ground, weigh
from radtrax.retrieval.matched_filter import (
    adaptive_window_background,
    apply_adaptive_mf,
)
from scipy.ndimage import uniform_filter

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(HERE / "fit_local_windows.py")


def around(values, window, guard=0):
    """The mean of each pixel's square of neighbours, without a smaller square in its
    middle if `guard` says so: the mean of radtrax's `adaptive_window_background`, which
    takes longer because it learns a variance as well."""
    total = uniform_filter(values, (window, window, 1)) * window**2
    if guard:
        total = total - uniform_filter(values, (guard, guard, 1)) * guard**2
    return total / (window**2 - guard**2)


def windowed(x, scene, window, guard=0):
    """Each pixel against its neighbours' mean, with one covariance for all."""
    left = x - around(x, window, guard)
    weights, noise = weigh(np.cov(left[scene.clean].T), scene.faint)
    return left @ weights / noise


def own_channels(x, scene, window):
    """radtrax's local filter: a mean and a variance for each channel, and no word about
    how the channels move together."""
    mean, variance = adaptive_window_background(x, window_size=window)
    score = np.asarray(apply_adaptive_mf(x, mean, variance, jnp.asarray(scene.faint)))
    return score * np.sqrt((scene.faint**2 / variance).sum(-1))  # in noises


def by_columns(values, scene, wide):
    """A filter of their own for every so many detector columns. The instrument's noise
    is added to each covariance, which has few pixels behind it."""
    light = scene.light[scene.clean].mean(0)
    floor = np.diag((scene.noise_at(light) / light) ** 2)
    out = np.zeros(scene.shape)
    for first in range(0, scene.shape[1], wide):
        here = slice(first, first + wide)
        x = values[:, here]
        x = x - x.mean(0) if wide == 1 else x - x.mean((0, 1))
        c = np.cov(x.reshape(-1, scene.bands).T)
        weights, noise = weigh(c + floor if wide == 1 else c, scene.faint)
        out[:, here] = x @ weights / noise
    return out


def clustered(x, kinds, scene, each_column=False):
    """A filter for each kind of ground, and if asked a zero for each kind in each
    column where it has enough pixels."""
    out = np.zeros(scene.shape)
    for k in range(kinds.max() + 1):
        mine = kinds == k
        if mine.sum() <= scene.bands + 2:
            continue
        y = x - x[mine].mean(0)
        if each_column:
            count = mine.sum(0)
            level = (
                np.where(mine[..., None], y, 0).sum(0) / np.maximum(count, 1)[:, None]
            )
            y = y - np.where(count[:, None] >= CONFIG["least"], level, 0)
        weights, noise = weigh(np.cov(y[mine].T), scene.faint)
        out[mine] = y[mine] @ weights / noise
    return out


class Fields:
    """The fields, and every way to read them: from ln(light) to a map in noises."""

    def __init__(self):
        self.scene = s = Scene("farmland")
        self.flat = even(s.ln, s.clean)
        self.fit = mixture(self.flat, s.clean, CONFIG["clusters"])
        shown = CONFIG["window"]
        level = lambda ln: even(ln, s.clean)
        part = functools.partial
        self.ways = {
            "one filter": self.single,
            "a zero for each column": lambda ln: self.single(level(ln)),
            "a mean and variances from the window": lambda ln: own_channels(
                level(ln), s, shown
            ),
            "a filter for each kind": self.with_kinds,
            "a filter for each kind, a zero for each kind and column": part(
                self.with_kinds, each_column=True
            ),
            "a filter for each kind, a mean from the window": part(
                self.with_kinds, window=shown
            ),
        }
        for wide in CONFIG["blocks"]:
            self.ways[f"a filter for each {wide} columns"] = lambda ln, w=wide: (
                by_columns(ln if w == 1 else level(ln), s, w)
            )
        for window in CONFIG["windows"]:
            self.ways[f"window {window}"] = lambda ln, w=window: windowed(
                level(ln), s, w
            )
            if window > CONFIG["guard"]:
                self.ways[f"window {window} with a guard"] = lambda ln, w=window: (
                    windowed(level(ln), s, w, CONFIG["guard"])
                )

    def single(self, x):
        readings, noise = one_ground(x, self.scene.clean, self.scene.faint)
        return readings / noise

    def with_kinds(self, ln, window=0, **more):
        x = even(ln, self.scene.clean)
        kinds = kinds_of(self.fit, x)
        if window:
            x = x - around(x, window)
        return clustered(x, kinds, self.scene, **more)


def judged(name):
    """The leaks that one way finds."""
    fields = Fields()
    return dict(name=name) | Judge(fields.scene)(fields.ways[name])
