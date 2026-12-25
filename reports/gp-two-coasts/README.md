# Two coasts, one peninsula

The data, fits and figures of tutorial 7.1 of the GP series in pyrox (`docs/gp/gp_graph.md`): the night-time sea temperature on both sides of Baja California. The sea is a graph of water cells, and its Laplacian gives one Gaussian field in two forms, a sparse precision (neighbours) and a sum of eigenvectors (patterns). The rivals are a Matérn kernel of the straight distance, and two such maps, one for each side of the peninsula.

The nights are chosen by a rule (`fetch_sst.py`): the clearest June nights of 2003 to 2022, at least three days apart. Ten of the odd years give the settings, 20 of the even years are the test, and 18 June 2013 is the night of the page and is in neither.

What came out:

- Settings of the graph: range 504 km, size 2.1 °C, noise 0.09 °C.
- Under a large hidden cloud (400 km of coast, 300 km out), the coast is predicted with an error of 1.22 °C by water and 2.30 °C by the straight distance, better on all 20 nights.
- Under a small strip (200 km of coast, 100 km out) the graph helps on the Pacific side (0.86 against 1.14 °C) and not in the Gulf (0.87 for both).
- Two separate maps of the straight distance are better than the graph at the coast (clouds 1.09 °C, on 19 of 20 nights; strips 0.78 against 0.86 °C) and worse in the open sea (0.58 against 0.49 °C), where the cut runs from the cape to the mainland. The graph cut at the same line, with a mean for each side, is as good as the graph in one piece (1.22 °C), so the difference is how the graph treats a coast: its nodes vary more there.
- Patterns: 38 of them keep 95 % of the variance and are far too few (clouds 1.94 °C, strips 1.02 °C). 194 (99 %) come close (1.30 and 0.92 °C), and 1,101 of the 1,656 (99.9 %) are as good as all. What is cut away acts as noise, and the readings are so exact that even 1 % of the variance is larger than their noise.
- One score takes 13 ms with the neighbours at 25 km and 0.76 s at 5 km. With 194 patterns it takes about half a millisecond at every spacing, after 0.6 s and 26 s for the patterns themselves.
- Two error bars hold 98 % of the hidden readings under the clouds and 93 % under the strips.

| File | What it is |
|---|---|
| `data/sst.npz` | 31 nights of Pathfinder 5.3 at 4 km (`sst` in hundredths of a °C, `missing` where not seen), `land`, `lat`, `lon`, `dates`, and `use`: fit, test or page |
| `data/clear.csv` | How much of the water near the peninsula was seen on each side, for every June night of 20 years |
| `fits/settings.json` | The settings with the highest score on ten nights, for every model |
| `fits/hidden.csv`, `hidden.json` | Every hole that was filled by every model, and the sums |
| `fits/times.csv` | Seconds per score for five spacings, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/graph.mjs` | Every figure in one module: what the tutorial's page loads |
| `graph.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The graph, both forms of the field, and the rivals |
| `check.py` | Compares both forms with the full covariance on a small sea; run it after a change in `model.py` |
| `fetch_sst.py` | How `data/` was made: CoastWatch's ERDDAP server, without an account |

```bash
pixi run data-pull --recursive reports/gp-two-coasts
pixi run dvc repro reports/gp-two-coasts/dvc.yaml      # the fits (about 10 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-two-coasts/html/graph.mjs ../pyrox/docs/gp/figures/
```
