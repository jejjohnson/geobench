# The water without oxygen, from a few neighbours

The data, fits and figures of tutorial 9.3 of the GP series in pyrox (`docs/gp/gp_vecchia.md`): dissolved oxygen in the tropical Pacific, 104,642 water bottles from 148 cruises (GLODAPv2.2023), 150° E to 70° W, 30° S to 30° N, down to 1,500 m. The table of the exact GP has 88 GB. With Vecchia's approximation every bottle listens to 30 others that come before it, and then the score is a sum of small problems.

| 15 hidden cruises, 12,346 bottles | Error, µmol/kg | Inside two error bars |
|---|--:|--:|
| Only the mean profile | 57.6 | |
| Mean of the bottles in the same box (5° × 5° × 100 m) | 25.9 | |
| 10 neighbours | 15.4 | 95 % |
| 30 neighbours | 14.4 | 95 % |
| 100 neighbours | 14.1 | 95 % |
| 30 neighbours, closest in km | 16.7 | 95 % |
| 30 neighbours of the ocean without its noise | 14.4 | 95 % |

What came out:

- **30 neighbours do for the score, and not for the map.** On a dense patch the map is 1.5 µmol/kg from the exact one. Over the whole box it is 5.4 from the map of 1,000 neighbours, because between two ship tracks the closest 30 hang at one or two stations. With 200 it is 3.3, where the error bar is 12.
- The volume with less than 20 µmol/kg depends on it too: 14.0 million km³ with 30 neighbours, 12.9 with 80, and 12.5 (11.8 to 13.1) with 200.
- **The size of the field can't be fitted this way.** With a larger size and a longer reach at the same roughness, the score of 30 neighbours rises by 120 nats where the exact one falls by 11.
- "Close" has to be what the kernel says: with 20 neighbours that are close in km, 1,199 nats are lost on the patch, against 35.
- The error bars are right on average, but not at each depth: 91 % are inside between 50 and 300 m, where the oxygen drops, and 97 % below.
- The neighbours of the ocean lose ten times fewer nats than those of the readings, and predict the hidden cruises equally well.

| File | What it is |
|---|---|
| `data/bottles.npz`, `land.json`, `heights.npy` | The bottles, the coast (Natural Earth) and the depth of the sea floor every half degree, from `fetch_bottles.py`, which names the sources |
| `fits/settings.json` | The fitted settings, the mean profile and what each of the four rounds found. The size is not fitted: the simpler model has no top in that direction |
| `fits/explain.json`, `explain.npz` | The patch of 4,742 bottles where the exact GP is possible: what each order, distance and number of neighbours loses, the ridge between size and reach, and the maps |
| `fits/hidden.json` | Errors and coverage on every tenth cruise, hidden as a whole |
| `fits/maps.json`, `maps.npz` | The volume of the layer, where it begins (median and 95 % range of 100 draws), and a check against 1,000 neighbours |
| `fits/cost.json` | Seconds and memory, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/vecchia.mjs` | Every figure in one module: what the tutorial's page loads |
| `oxygen.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The data, the kernel, the score and the prediction, on gaussx |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx`: gaussx and pyrox at the commits that brought Vecchia's approximation |

```bash
pixi run data-pull --recursive reports/gp-ocean-oxygen
pixi run dvc repro reports/gp-ocean-oxygen/dvc.yaml      # the fits (about an hour on four cores, 8 GB) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ocean-oxygen/html/vecchia.mjs ../pyrox/docs/gp/figures/
```
