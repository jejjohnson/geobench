# The full retrieval

The fits and figures of chapter 15 of the methane series in plumax (`docs/methane/`): how much methane is in a pixel, with everything else that darkens its light in the same fit. The first two pages run on the desert of chapter 12, the third on Dutch fields that Tanager-1 saw on 26 April and 3 May 2025. Each page has its own fit, its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 15.1 Optimal estimation (`ftm_optimal_estimation.md`) | `fit_optimal_estimation.py`, `draw_optimal_estimation.py`, `optimal_estimation.js` | `methane-optimal-estimation` |
| 15.2 The flat prior (`ftm_flat_prior.md`) | `fit_flat_prior.py`, `draw_flat_prior.py`, `flat_prior.js` | `methane-flat-prior` |
| 15.3 Methane, water and surface (`ftm_together.md`) | `fit_together.py`, `draw_together.py`, `together.js` | `methane-together` |

## What it says

**15.1 Optimal estimation**

- **Three steps** lead from a guess of no plume to 29,952 ± 221 ppm m where 30,000 are.
- **A tight guess** (1 % of the column) gives clean pixels an error of 119 instead of 165 ppm m, and pulls every plume towards zero.
- **Tanager's channels see one number of the column**: 1.2 degrees of freedom for ten layers, and 2.5 with the colours of TROPOMI.

**15.2 The flat prior**

- **One step with a flat guess is the matched filter**, to 11 digits, once the ground is in the noise as a covariance or in the state as patterns.
- **Over clean desert** the filter scatters by 281 ppm m and the full retrieval by 420, whose level is 2,300 too low and whose own error bar says 178.
- **Gas that is everywhere** reads 0 in the filter, and 985 of 1,000 in the retrieval. Below about 100 pixels to learn from, the retrieval is the better one.

**15.3 Methane, water and surface**

- **Gas alone** makes crops read 8,140 (26 April) and 7,630 ppm m (3 May) more than bare soil, half of the air's methane. With water and five shapes of the ground it's 63 less and 127 more.
- **The water** comes out 13 % above ERA5's on both days, and its rise of 48 % is ERA5's.
- **The level of the methane** is 10 % too low on both days, and the same leftover of up to 1.7 % is in both pictures. The two days agree to 0.7 %.
- **More shapes of the ground** always fit better. From eight on the methane gets worse.

| File | What it is |
|---|---|
| `sky.py` | The light of a pixel as a formula of gas, water and ground, through the light model of `reports/ftm-full-light`, and the retrieval |
| `fetch_era5.py` | Writes `data/era5.json`: the water and the pressure above the scenes. Not a stage: `data.dvc` holds what it wrote. It needs `uv run --with numcodecs` |
| `drawing.py` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-retrieval reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-retrieval/dvc.yaml
cp reports/ftm-retrieval/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored in whole numbers by `reports/ftm-matched-filter`; ERA5 by the Copernicus Climate Change Service (contains modified Copernicus Climate Change Service information, 2024 and 2025), from Google's open copy; and the sources of `reports/ftm-full-light` for the light model.
