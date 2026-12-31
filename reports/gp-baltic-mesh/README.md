# The salt of the Baltic Sea, on triangles

The data, fits and figures of tutorial 9.2 of the GP series in pyrox (`docs/gp/gp_spde.md`): the surface salinity of the Baltic Sea, one map for 2004 to 2019 from 67,852 ship casts of the World Ocean Database. The table of the exact GP has 37 GB. A Matérn field with smoothness 1 is the answer to an equation, and solved on triangles that cover the water it has a sparse precision: 56,061 entries at 20 km, whose factor needs 1 MB.

The noise of a cast is the scatter of the casts in its region, measured before the fit, times one fitted factor.

| Typical error in hidden circles of 50 km | Kattegat and straits | Gulfs of Finland and Riga | Open sea |
|---|--:|--:|--:|
| Mean of the nearest 20 casts | 2.63 | 0.65 | 0.53 |
| Straight distance, on a mesh that ignores the land | 2.45 | 0.65 | 0.49 |
| Mesh of the water | 2.90 | 0.91 | 0.55 |
| Mesh of the water, evened out | 2.76 | 0.91 | 0.56 |
| Mesh of the water, one noise for all | 3.76 | 1.02 | 0.53 |
| Mesh of the water, 40 km edges | 3.29 | 1.00 | 0.57 |
| Mesh of the water, 12 km edges | 2.83 | 0.83 | 0.51 |
| The same, one mean per cell and month | 2.55 | 0.73 | 0.48 |
| Straight distance, one mean per cell and month | 2.25 | 0.57 | 0.45 |

What came out:

- **The coast did not pay off.** The mesh of the water has the better score (by 313 nats), but it does not predict better than a mesh that ignores the land: worse in the straits (0.15 to 0.74, 95 % of the draws of whole circles), a tie elsewhere, and a tie in single hidden cells.
- A noise per region is worth 60,000 nats against one noise for all casts.
- The fitted range follows the triangles: 157 km with edges of 40 km, 230 with 20, 284 with 12 and 297 with 6. The score does not show it: the 40 km mesh has the highest one of the four, and the largest errors of the three that were tested on hidden circles.
- The prior varies more between two coasts (up to 3.6 times what was asked for). Evening this out does not help: 41 nats worse, a range at the upper limit, and no measurable difference in the hidden circles.
- One mean per cell and month is better than single casts.
- Against the exact Matérn on 493 casts, the triangles lose 7 nats at 12 edges per range and 0.5 at 24.

| File | What it is |
|---|---|
| `data/casts.npz` | Place, day and median salinity of the top 5.5 m of 81,181 casts, from `fetch_casts.py`. The page uses the 67,852 that lie in the Baltic and the Kattegat |
| `data/meshes.npz`, `land.json` | The triangles and the coast, from `make_meshes.py` (Natural Earth, the generator Triangle) |
| `fits/settings.json`, `maps.npz` | The settings with the highest score for nine models, and the map of the page |
| `fits/hidden.json` | Errors, coverage and 95 % ranges of the differences, for circles and for single cells |
| `fits/hidden.csv`, `single.csv` | Every hidden cell and every model |
| `fits/explain.json`, `explain.npz` | The mesh against the exact kernel, the edge of a mesh, the prior between two coasts, and the sizes of four meshes |
| `fits/times.csv` | Seconds per score, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/spde.mjs` | Every figure in one module: what the tutorial's page loads |
| `mesh.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The precision, the readings in it, the score and the fit |
| `check.py` | The score, the map and the error bars against dense algebra, on 400 casts |

```bash
pixi run data-pull --recursive reports/gp-baltic-mesh
pixi run dvc repro reports/gp-baltic-mesh/dvc.yaml      # the fits (about 15 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-baltic-mesh/html/spde.mjs ../pyrox/docs/gp/figures/
```
