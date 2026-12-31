"""When two satellites flew over the middle of the Permian looks, and how cloudy it was.

The scenes of Sentinel-2 and of Landsat 8 and 9 are listed by the open Earth Search
catalogue (https://earth-search.aws.element84.com), without an account.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fetch_overpasses
"""

import json
import urllib.request

from looks import HERE

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def scenes(collection):
    """The time and the cloud cover [%] of every scene that holds the place."""
    (east, north), wide = CONFIG["place"], CONFIG["wide"]
    asked = dict(
        collections=[collection],
        bbox=[east - wide, north - wide, east + wide, north + wide],
        datetime="{}T00:00:00Z/{}T23:59:59Z".format(*CONFIG["between"]),
        limit=CONFIG["most"],
    )
    request = urllib.request.Request(
        CONFIG["catalogue"],
        json.dumps(asked).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as answer:
        found = json.load(answer)
    if found["numberMatched"] != len(found["features"]):
        raise ValueError(f"{collection}: the catalogue did not send every scene")
    # a scene that was processed twice is listed twice, with the same time
    rows = {}
    for f in found["features"]:
        when = f["properties"]["datetime"][:16]
        rows.setdefault(when, f["properties"]["eo:cloud_cover"])
    return [[when, round(float(cloud), 2)] for when, cloud in sorted(rows.items())]


if __name__ == "__main__":
    out = {name: scenes(of) for name, of in CONFIG["collections"].items()}
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    (folder / "overpasses.json").write_text(json.dumps(out))
    print({name: len(rows) for name, rows in out.items()})
