"""Read small pieces of two open archives: pictures of Sentinel-2 and the outlines of
Overture Maps."""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from urllib.parse import urlencode

import aiohttp
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import from_bounds

from geobench.core.download import download


os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):  # the network's own certificates
    if name in os.environ:
        os.environ.setdefault("CURL_CA_BUNDLE", os.environ[name])


def squares(scene, bands, corners, pixels, unit=10.0):
    """Squares of a scene, (square, band, row, column), on pixels of `unit` m.

    Args:
        scene: The folder of a Sentinel-2 scene, with a GeoTIFF for each band.
        bands: Their names.
        corners: The north-west corner of each square in the scene's own map (m).
        pixels: The side of a square.
        unit: The side of a pixel (m). A band with wider pixels is cut into smaller ones
            of the same value, and nothing is smoothed.
    """
    wide = pixels * unit

    def one(band):
        with rasterio.open(f"{scene}/{band}.tif") as file:
            return [
                file.read(
                    1,
                    window=from_bounds(x, y - wide, x + wide, y, file.transform),
                    out_shape=(pixels, pixels),
                )
                for x, y in corners
            ]

    with ThreadPoolExecutor(len(bands)) as pool:
        return np.stack(list(pool.map(one, bands)), 1)


def again(get, tries=5):
    """What `get()` gives, asked again after a while if the network drops it."""
    for k in range(tries):
        try:
            return get()
        except (OSError, aiohttp.ClientError):
            if k == tries - 1:
                raise
            time.sleep(2**k)


@cache
def _files(host, release, kind):
    """The files of one of Overture's types, each with its table of contents."""
    prefix = f"release/{release}/theme=base/type={kind}/"
    asked = {"list-type": 2, "prefix": prefix}
    listing = download(f"{host}?{urlencode(asked)}").decode()
    keys = [f"{host}/{key}" for key in re.findall(r"<Key>([^<]*)", listing)]
    look = lambda url: pq.ParquetFile(fsspec.open(url, block_size=2**20).open())
    with ThreadPoolExecutor(8) as pool:
        return list(
            pool.map(lambda url: (url, again(lambda: look(url).metadata)), keys)
        )


def outlines(host, release, kind, box):
    """Overture's features of one type that touch a box, as an Arrow table.

    Args:
        host: The address of the archive.
        release: The name of the release.
        kind: The type, such as `land_use`.
        box: West, south, east, north in degrees.
    """
    west, south, east, north = box
    columns = ["id", "geometry", "class", "sources", "source_tags", "bbox"]

    def one(file):
        url, contents = file
        where = {contents.schema.column(k).path: k for k in range(contents.num_columns)}

        def touches(group):
            limits = lambda c: group.column(where[f"bbox.{c}"]).statistics
            return (
                limits("xmin").min <= east
                and limits("xmax").max >= west
                and limits("ymin").min <= north
                and limits("ymax").max >= south
            )

        groups = [
            g for g in range(contents.num_row_groups) if touches(contents.row_group(g))
        ]
        if not groups:
            return []
        whole = lambda: pq.ParquetFile(
            fsspec.open(url, block_size=2**20).open(), metadata=contents
        ).read_row_groups(groups, columns=columns)
        table = again(whole)
        edge = lambda c: pc.struct_field(table["bbox"], c)
        across = pc.and_(
            pc.less_equal(edge("xmin"), east), pc.greater_equal(edge("xmax"), west)
        )
        along = pc.and_(
            pc.less_equal(edge("ymin"), north), pc.greater_equal(edge("ymax"), south)
        )
        return [table.filter(pc.and_(across, along))]

    with ThreadPoolExecutor(8) as pool:
        return pa.concat_tables(
            [
                table
                for found in pool.map(one, _files(host, release, kind))
                for table in found
            ],
            promote_options="default",
        )
