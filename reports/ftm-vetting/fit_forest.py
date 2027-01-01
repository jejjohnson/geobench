"""Tutorial 18.8, a false-plume classifier: a random forest that learns from leaks put
into 16 scenes, tested in scenes it never saw."""

import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from candidates import HERE, is_ours, look
from fit_shape import measure
from hunt import RATES
from masks import Map
from plumax.geo import PlumeQNDFeatures
from scipy.ndimage import binary_dilation
from trials import layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def rows_of(scene, pictures, masks):
    """One row of features for each candidate: the operator's (contrast, z-score,
    quantiles of the map and of the brightness) and the plain ones."""
    _, strange, bright = pictures
    z = pictures[0]
    labels = np.zeros(scene.shape, int)
    for i, mask in enumerate(masks):
        labels[mask] = i + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = PlumeQNDFeatures(**CONFIG["features"])(labels, z, bright)
    table = table.reset_index(drop=True).select_dtypes("number")
    table = table.drop(columns=[c for c in table if c in CONFIG["dropped"]])
    more = []
    for mask in masks:
        ring = binary_dilation(mask, iterations=CONFIG["ring"]) & ~mask
        shape = measure(mask)
        more.append(
            dict(
                pixels=shape["area"],
                top=float(z[mask].max()),
                mean=float(z[mask].mean()),
                strange=float(strange[mask].mean()),
                bright=float(bright[mask].mean()),
                step=float(bright[mask].mean() - bright[ring].mean()),
                halo=float(z[ring].mean()),
                width=shape["width"],
                stretch=shape["stretch"],
                solid=shape["solid"],
            )
        )
    return pd.concat([table, pd.DataFrame(more)], axis=1)


def one_scene(name):
    """The candidates of a scene and their features, with what they are."""
    map_ = Map(name)
    scene = map_.scene
    line = CONFIG["line"]
    found = map_.finds(map_.empty, line)
    pictures = look(scene.ln, scene)[0]
    known = [bool(map_.mask[m].any()) for m in found]
    false = [
        not k and bool(scene.clean[m].all()) for k, m in zip(known, found, strict=True)
    ]
    parts = [
        rows_of(scene, pictures, found).assign(
            kind=np.select([known, false], ["published", "false"], "unknown"), rate=0.0
        )
    ]
    old = np.any(found, axis=0)
    for one in layouts(scene, "ragged", CONFIG["layouts"], seed=CONFIG["seed"]):
        for k in CONFIG["rates"]:
            pictures = look(scene.ln + scene.darker(RATES[k] * one.gas), scene)[0]
            masks = [
                m for m in map_.finds(pictures[0], line) if is_ours(m, one.names, old)
            ]
            if masks:
                parts.append(
                    rows_of(scene, pictures, masks).assign(kind="leak", rate=RATES[k])
                )
    return pd.concat(parts, ignore_index=True).assign(scene=name)


if __name__ == "__main__":
    file = HERE / "fits/features.csv"
    names = [*CONFIG["learn"], *CONFIG["test"]]
    with ProcessPoolExecutor(CONFIG["at_once"], get_context("spawn")) as pool:
        table = pd.concat(pool.map(one_scene, names), ignore_index=True)
    table.to_csv(file, index=False, float_format="%.5g")
    print(table.groupby(["scene", "kind"]).size().unstack())
    print(table.columns.tolist())
