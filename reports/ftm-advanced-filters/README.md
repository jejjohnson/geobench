# Advanced matched filters

The fits and figures of chapter 13 of the methane series in plumax (`docs/methane/`): what to do when the ground isn't one bell curve. Every page breaks one assumption of chapter 12 (`reports/ftm-matched-filter`) and repairs it, on real scenes of Tanager-1.

| Page | Scripts | Ground | Bench in the browser |
|---|---|---|---|
| 13.1 Clusters (`ftm_clusters.md`) | `fit_clusters.py`, `draw_clusters.py`, `clusters.js` | Buenos Aires | `methane-clusters` |
| 13.2 How many clusters (`ftm_how_many_clusters.md`) | `fit_how_many_clusters.py`, `draw_how_many_clusters.py`, `how_many_clusters.js` | Buenos Aires | `methane-how-many-clusters` |
| 13.3 Windows and columns (`ftm_local_windows.md`) | `fit_local_windows.py`, `draw_local_windows.py`, `local_windows.js` | fields in Flevoland | `methane-local-windows` |
| 13.4 Two passes (`ftm_two_passes.md`) | `fit_two_passes.py`, `draw_two_passes.py`, `two_passes.js` | small pieces of the Syrian desert | `methane-two-passes` |
| 13.5 Sparse and positive (`ftm_sparse.md`) | `fit_sparse.py`, `draw_sparse.py`, `sparse.js` | the Syrian desert | `methane-sparse` |
| 13.6 Heavy tails (`ftm_heavy_tails.md`) | `fit_heavy_tails.py`, `draw_heavy_tails.py`, `heavy_tails.js` | Buenos Aires | `methane-heavy-tails` |
| 13.7 Several gases (`ftm_several_gases.md`) | `fit_several_gases.py`, `draw_several_gases.py`, `several_gases.js` | the Syrian desert | `methane-several-gases` |
| 13.8 Many scenes (`ftm_many_scenes.md`) | `fit_many_scenes.py`, `draw_many_scenes.py`, `many_scenes.js` | twelve other deserts | `methane-many-scenes` |

## How a method is judged

`hunt.Judge` puts 96 leaks of each size into clean ground, as smooth plumes in a wind of 3 m/s (48 in 13.5), sorts the pixels again and learns every zero and every filter again, so that the leaks can spoil them. A Gaussian mixture is the exception: it's fitted once, without the leaks. 13.1 also fits it again with each of them: 312 kg/h in place of 313. A find is five touching pixels above a line, and each method gets the line that leaves ten false finds in the clean ground. The number of a method is the leak that it finds half of the time, with the range of 8 of 10 redraws of the leaks.

## What it says

**13.1 and 13.2 Kinds of ground**, Buenos Aires

- **One filter promises one noise**, 441 ppm m. It has 294 on bright ground and 1,780 on the darkest. It finds half of the leaks of 449 kg/h, a filter for each of four kinds 313, and the same one filter with a zero and a noise for each kind 322.
- **From one cluster to two** is the big step. Hard clusters gain nothing after that, pixels that are shared out go on to 298 kg/h with 32.
- **A plume of n pixels in a cluster of N** keeps (1 - n/N)(1 - channels/N) of its gas: 43 % for 45 pixels in 150.

**13.3 Windows and columns**, fields in Flevoland

- One filter 757 kg/h, a zero per detector column 583, windows 615 or more, a zero per column and then four kinds of ground 285, a zero for each kind and column 259.

**13.4 Two passes**, pieces of 120 by 100 pixels

- A leak of 10 t/h along a detector column reads 16 % of its gas in the first pass and 96 % after three more. Across the columns it is 68 % and, after one more, 94 %. Too many passes make faint plumes too strong.

**13.5 Sparse and positive**, the desert

- A price on gas takes the error of a pixel from 199 to 54 ppm m with leaks of 100 kg/h in the scene, changes none of the finds, and takes more than half of the mass of a leak of 234 kg/h.

**13.6 Heavy tails**, Buenos Aires

- At ten false finds: the filter 449 kg/h, ACE 339, a t law 292. That is with 30 degrees of freedom, the best of five tries on the same leaks; with 3, close to the 3.7 that fit the ground, it is 339. Without the logarithm the filter needs 786.

**13.7 Several gases**, the desert

- A flare's carbon dioxide fakes 1 % of its methane. Carbon monoxide matters more: 1,000 ppm m fake -103. All twelve published plumes read less than no carbon monoxide, and we don't know why. All five gases in the fit, or a slope across the window, don't repair it.

**13.8 Many scenes**, twelve deserts for a thirteenth

- The archive's filter has 1.15 times the least noise, which beats what fewer than about 200 pixels on the spot can teach. The zeros of the columns are taken as known there. The stripes of the detector turned upside down between October 2024 and February 2025. The centres of its channels moved by 0.22 nm between the same two groups of scenes.

| File | What it is |
|---|---|
| `hunt.py` | A scene of chapter 12 ready to be searched (`Scene`), a zero for each detector column (`even`), the filter (`weigh`), and the judge |
| `grounds.py` | Mixtures of grounds, hard, shared and soft (13.2, 13.6) |
| `nearby.py` | Backgrounds from windows, detector columns and kinds (13.3) |
| `fetch_archive.py` | Reads strips of twelve deserts from Planet's open data into `archive/`. Not a stage: `archive.dvc` holds what it wrote |
| `figures.py`, `kit.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-advanced-filters reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-advanced-filters/dvc.yaml
cp reports/ftm-advanced-filters/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored in whole numbers here; the plumes that come with it, by Carbon Mapper; and the sources of `reports/ftm-full-light` for the light model.
