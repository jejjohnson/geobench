"""How wide is the hillside that matters? The evidence of the models of tutorial 13.7 for slopes that are taken after blurs of several widths."""

import json

import numpy as np
from fields import HERE, Votes
from fit_hillsides import CONFIG as FIT, Kind
from hillside import CONFIG as HILLS, network, settle, winds
from rain import stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    net, widths = network()
    wind, teach = winds(net.where), np.full(len(net.y), True)
    seed, start = HILLS["seed"], None
    out = dict(widths=CONFIG["widths"])
    for name in CONFIG["kinds"]:
        out[name] = []
        for wide in CONFIG["widths"] if name != "land" else CONFIG["widths"][:1]:
            kind = Kind(name, net, net.rises[widths.index(wide)], wind)
            fit = settle(kind.model, kind.gauges(teach), net.votes, seed=seed, start=start)
            start = fit.top[:9]
            out[name].append(fit.evidence)
            print(name, wide, round(fit.evidence, 1), round(fit.worth()), flush=True)
    # the same question to the 110 long records alone
    old = np.arange(len(net.y)) < len(stations()[0])
    few = net._replace(where=net.where[old], y=net.y[old], votes=Votes(*(v[old] for v in net.votes)), land=net.land[old], X=net.X[old], rises=net.rises[:, old])
    out["few"] = {}
    for name in CONFIG["kinds"]:
        kind = Kind(name, few, few.rises[widths.index(FIT["width"])], tuple(v[old] for v in wind))
        out["few"][name] = settle(kind.model, kind.gauges(teach[old]), few.votes, seed=seed).evidence
    print(out["few"])
    (HERE / "fits/hillside_widths.json").write_text(json.dumps(out))
