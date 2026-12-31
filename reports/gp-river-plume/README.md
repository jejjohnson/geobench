# How noisy is one reading of the plume of the Amazon

The data, fits and figures of tutorial 10.1 of the GP series in pyrox (`docs/gp/gp_fitc_vfe.md`): the salinity of the sea off the mouth of the Amazon from the satellite SMOS, in eight windows of nine days in 2024. A few hundred inducing places don't see everything. FITC calls the rest noise and so has another model, VFE takes it off the score and so has a bound. The question is what this does to the noise that each of them finds.

Two answers don't need any inducing places: the exact GP on every third cell (about 3,300 readings), and the difference of an ascending and a descending pass over the same cell within a day, which needs no GP at all.

| Noise of one reading, psu | 2 September | Eight windows, mean difference to the exact GP |
|---|--:|--:|
| Crossing passes, no GP | 0.65 | +0.03 |
| Exact GP | 0.63 | 0 |
| VFE, 400 places that stay | 0.82 | +0.18 |
| FITC, 400 places that stay | 0.67 | +0.07 |
| Exact GP on 400 random readings, five draws | 0.74 | +0.06 |
| VFE, 150 places that it may move | 0.84 | +0.19 |
| FITC, 150 places that it may move | 0.0088 | −0.71 |

The fits with places that move stop after 200 steps. With 600 steps FITC is at 0.0055 psu on 2 September, and still falling.

What came out:

- **FITC with places that move finds no noise, in all eight windows**, with a score that is 486 to 998 nats above the exact one. It calls the noise a part of the sea that the places don't see.
- **VFE finds too much noise in all eight windows**, and too smooth a sea. With 1,600 places for 3,347 readings it is still at 0.72 psu.
- The tighter bound of Titsias (2025) recovers up to half of the missing nats with the settings held, and changes the fitted noise by less than 0.01 psu.
- The maps of VFE and FITC with the same settings and places are about equally good (with 400 places 0.30 and 0.33 psu from the exact one).
- **22 passes, each hidden once**: per reading, VFE and FITC with 400 places are both 0.05 ± 0.02 nats behind the exact GP. FITC with moved places is 0.35 ± 0.14 behind, and worse than the exact GP in all 22.
- **The whole season** (92 days, 34,903 readings, a table of 9.7 GB): the crossing passes say 0.70 psu, and everything else is too high: VFE 1.08 and 1.02 with 400 and 1,200 places, FITC 0.99 and 0.87, and 3,000 random readings 0.92 to 1.03. The settings are better learned on short windows with all their readings.

| File | What it is |
|---|---|
| `data/salinity.npz`, `land.json` | 532,915 readings with place, day, direction and claimed error, and the coast (Natural Earth), from `fetch_salinity.py`, which names the sources |
| `fits/crossings.json` | The noise from the crossing passes, and how far neighbouring cells are correlated |
| `fits/settings.json` | The exact GP: five settings in each window |
| `fits/windows.json` | The noise that each score finds in each window, with places that stay and that move |
| `fits/places.json` | 2 September with 25 to 1,600 places: four scores, their settings and their maps |
| `fits/move.json` | The two climbs in which 150 places move, step by step |
| `fits/maps.json`, `maps.npz` | The maps of the page, and the readings along 47° W |
| `fits/hidden.json` | 22 passes, hidden one at a time and predicted |
| `fits/season.json` | All 92 days from July to September, where the exact GP doesn't fit |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/fitc_vfe.mjs` | Every figure in one module: what the tutorial's page loads |
| `river.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/) and [`gp-ozone-hole/`](../gp-ozone-hole/) |
| `model.py` | The readings, the kernel, the exact GP and the four scores |
| `check.py` | All of these against dense algebra, on 200 readings |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-river-plume
pixi run dvc repro reports/gp-river-plume/dvc.yaml      # the fits (about an hour on four cores, 9 GB) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-river-plume/html/fitc_vfe.mjs ../pyrox/docs/gp/figures/
```
