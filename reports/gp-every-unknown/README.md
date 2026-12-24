# One model, every unknown

The data, fits and figures of the page that opens Part III of the GP tutorials in pyrox (`docs/gp/gp_unknowns*.md`): the temperature at 300 m in the Weddell Sea in the winter of 2023, from 270 profiles of 72 Argo floats, 205 of them taken under the ice without a position. The usual map takes the mean, the settings, the places and the noise as known. Here each of them can be opened, in all 16 combinations.

| File | What it is |
|---|---|
| `data/floats.csv` | 11,075 cycles of 82 floats, December 2021 to January 2026: place, the flag of the position (8 is an estimate), and the temperature at 10, 20 and 300 m |
| `data/floor.csv` | Height of the ground on a coarse grid, for the coast and the 300 m limit of the map |
| `fits/drift.csv` | Hidden stretches of known tracks: how far off the guess is, and how far it says it can be |
| `fits/maps.npz` | The 16 maps with their error bars, and the draws of the settings, the noise and the places |
| `fits/ridge.npz` | The score for every size and width |
| `fits/gaps.csv`, `when.csv` | The missing readings at 10 m, filled with and without the reason, and the draws of the limit |
| `fits/hidden.csv` | Does the temperature find a float? 19 floats with their fixes hidden |
| `fits/left_out.csv` | Is a smaller error bar a better one? Floats with a fix, left out and predicted |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/unknowns.mjs` | Every figure in one module: what the tutorial's pages load |
| `unknowns.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The readings, the track of a lost float, and one sampler for every unknown |
| `fetch_floats.py` | How `data/` was made: the public Argo store (doi 10.17882/42182) and Terrain Tiles, both without an account |

```bash
pixi run data-pull --recursive reports/gp-every-unknown
pixi run dvc repro reports/gp-every-unknown/dvc.yaml      # the fits (about 35 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-every-unknown/html/unknowns.mjs ../pyrox/docs/gp/figures/
```
