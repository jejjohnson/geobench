"""What a network says about every picture of a world: `python logits.py <scene> <net>`
writes `logits/<net>.npz`, and `Said` reads it."""

import sys

import numpy as np
from worlds import HERE, World  # first: it sets the path to chapter 16
import equinox as eqx
from net import Detector, read, restore


def load(net):
    """A network of chapter 16, or one of ours (`member_...`)."""
    if net.startswith("member"):
        return eqx.tree_deserialise_leaves(HERE / f"nets/{net}.eqx", Detector.begin(0))
    return restore(net)


class Said:
    """The logits of a network, for the ground without our leaks and for each picture."""

    def __init__(self, net):
        with np.load(HERE / f"logits/{net}.npz") as f:
            self.data = {k: f[k] for k in f.files}
        self.empty = self.data["empty"].astype("float32")

    def at(self, part, layout, rate):
        return self.data[part][layout, rate].astype("float32")


if __name__ == "__main__":
    scene, name = sys.argv[1:]
    world, net = World(scene), load(name)
    ask = lambda maps: np.asarray(read(net, maps)).astype("float16")
    out = dict(empty=ask(world.empty))
    for part in ("practice", "test"):
        rows = {}
        for i, k, maps, _, _ in world.leaks(part):
            rows[i, k] = ask(maps)
        many = [1 + max(k[a] for k in rows) for a in (0, 1)]
        out[part] = np.stack(
            [np.stack([rows[i, k] for k in range(many[1])]) for i in range(many[0])]
        )
    (HERE / "logits").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"logits/{name}.npz", **out)
    print(name, {k: v.shape for k, v in out.items()})
