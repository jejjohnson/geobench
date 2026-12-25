# Matheron's rule on the sea floor

The data, fits and figures of tutorial 7.2 of the GP series in pyrox (`docs/gp/gp_matheron.md`): how deep is the sill of the Samoan Passage, if all we have is six ship crossings? Every sample is a draw from the prior, made with an FFT on a torus, plus a correction for what the ships would have read on it.

The depths are GEBCO 2025, averaged over one arc minute, in boxes of 120 × 96 places. The sill is the shallowest place on the deepest route between the first and the last crossing.

What came out:

- The rule is exact: on 312 places its formula gives the dense posterior's covariance to 14 digits (`check.py`), the torus gives the kernel to rounding, and the errors of the samples fall with the square root of their number (`fits/passage.json`).
- 1,000 sea floors take 3.3 s on one core, and 25 s if we factor the posterior covariance of the map.
- Samoan Passage: 95 % of the possible sills are between 4,546 and 4,909 m, the real one is at 4,863 m, and the one of the best guess at 4,774 m.
- In 57 other boxes the 95 % range holds the real sill 45 times, not 54. The possible sills are too shallow by 54 ± 22 m on average, and as one number the best guess is closer (143 m against 170 m). Drawing each place on its own, from its error bar, holds 19 of 57. Our reading: real channels are more connected than a Gaussian with the same covariance.
- On a fixed line the best guess is too deep by 270 ± 59 m, as the theory says, and the samples are off by 12 ± 55 m. Their 95 % range holds the real depth in 37 of 57 boxes.
- The Matérn-3/2 has the highest score in 48 of the 57 boxes, but the 1/2 is better for the sill (a CRPS of 68 m against 82 m; the difference is 13.8 ± 5.4 m, and it is better in 44 boxes). Its fits lean on the bounds of the search in `model.py`: the noise on 1 m in 56 boxes, and the reach on 300 km in 23.

| File | What it is |
|---|---|
| `data/floor.npz` | `depth` in m, boxes × 120 × 96 from the south-west corner (`west`, `south`), and the `share` of each box that ships have measured. Box 0 is the Samoan Passage, 1 to 57 are the test |
| `fits/passage.json` | The settings, the sills, the comparison with the dense posterior and the times |
| `fits/passage.npz` | The best guess and its error bars, the 1,000 sills, and how often each place is the sill |
| `fits/boxes.csv`, `boxes.json` | The sill, and the shallowest place on one line, in each of the 57 boxes, and the scores of every way |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/matheron.mjs` | Every figure in one module: what the tutorial's page loads |
| `matheron.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The kernel, the score and its slopes, the rule, and the sill of a map |
| `check.py` | Compares `model.py` with the dense formulas on a small example; run it after a change there |
| `fetch_floor.py` | How `data/` was made, with the rule that chose the 57 boxes: two files of GEBCO from CEDA, without an account |

```bash
pixi run data-pull --recursive reports/gp-matheron-rule
pixi run dvc repro reports/gp-matheron-rule/dvc.yaml      # the fits (about 15 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-matheron-rule/html/matheron.mjs ../pyrox/docs/gp/figures/
```
