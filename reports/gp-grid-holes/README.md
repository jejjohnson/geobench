# A grid with holes

The data, fits and figures of tutorial 8.4 of the GP series in pyrox (`docs/gp/gp_holes.md`): the spring bloom of 2021 in the Bay of Biscay, as MODIS on Aqua saw it, on 120 days and at 1,353 places. Clouds hide 66.5 % of the cells. The covariance of the full table is a Kronecker product of two small matrices, and the readings see it through a mask, so conjugate gradients solve with products only (the latent Kronecker structure of Lin et al., 2025).

The test takes the 40 days that were seen best and puts the clouds of another day over each. The rivals are the mean of the place, the last thing seen, a straight line in time, DINEOF (Beckers and Rixen 2003, with the filter of Alvera-Azcárate et al. 2009), and the same model with the readings of one day only.

What came out:

- Settings: memory 1.7 days, reach 233 km, size 0.292 and noise 0.01 (log₁₀ units). The noise is at the floor that we set, because an exponential kernel is rough enough to take on the noise too.
- Under borrowed clouds (21,483 hidden readings) the typical error is 0.129, against 0.191 for DINEOF, 0.180 for a straight line in time, 0.178 with the same day only, 0.235 for the last thing seen and 0.287 for the mean. It is better than DINEOF on 37 of the 40 days, and two error bars hold 95 %.
- On 2,129 readings the best guess agrees with the full matrix to 1e-4, and the error bars from 64 draws are as good as 64 draws can be.
- The weights of the whole bay take 8 s on four cores, 64 possible springs 3.8 minutes, and one score with its slopes 2.2 minutes. No matrix is larger than 1,353 x 1,353, except the 54,406 x 300 of the preconditioner.
- On a table of 60 days and 200 places the patch of tutorial 3.3 is fastest up to 14 % holes, the full grid up to about 92 %, and then the dense solve. The count of multiplications puts the second border at 85 %.
- For the slopes of the score, draws from the prior (cheap on a grid) are the best probes: with eight of them the error is about six times smaller than with probes from the preconditioner. Our first search, with those, wandered.

| File | What it is |
|---|---|
| `data/bay.npz` | `log_chl`, the log₁₀ of the chlorophyll in mg/m³ for 120 days on a map of 27 x 54 cells of 1/6°, NaN where not seen, with `lat`, `lon` and `dates` |
| `fits/settings.json` | The four settings with the highest score on all 54,406 readings |
| `fits/map.npz` | The best guess and the error bar (64 draws) of every cell, and the mean of every place |
| `fits/dineof.npz` | What DINEOF fills in, for each of the four rounds, with the number of patterns and the filter that it chose |
| `fits/hidden.npz`, `hidden.json` | Every hidden reading with every prediction, and the sums |
| `fits/line.json` | The solver against the full matrix, on the 2,129 readings at 45.6° N |
| `fits/times.csv`, `times.json` | Seconds for the weights against the share of holes on a small table, and for the whole bay, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/holes.mjs` | Every figure in one module: what the tutorial's page loads |
| `holes.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The product through the mask, the preconditioner, conjugate gradients, the score with its slopes, and the draws |
| `dineof.py`, `hide.py` | The borrowed clouds and DINEOF, and then all the other ways |
| `line.py`, `times.py` | The check against the full matrix, and the clock |
| `fetch_bloom.py` | How `data/` was made: CoastWatch's ERDDAP server, without an account |

```bash
pixi run data-pull --recursive reports/gp-grid-holes
pixi run dvc repro reports/gp-grid-holes/dvc.yaml      # the fits (about half an hour on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-grid-holes/html/holes.mjs ../pyrox/docs/gp/figures/
```
