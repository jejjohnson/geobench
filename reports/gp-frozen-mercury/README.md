# Winters that are colder than a mercury thermometer can read

The data, fits and figures of tutorial 14.4 of the GP series in pyrox (`docs/gp/gp_gaps.md`): what to do with readings that are missing, below a limit, or missing because of their value. The observations are the daily mean temperatures of Yakutsk (Siberia, 62° N) in 45 winters, 1975 to 2020, from NOAA's Global Surface Summary of the Day. The temperatures are real, and the thermometer is ours: we hide every day below −38.83 °C, where mercury freezes, and also a tenth of all days for no reason. Each way learns its settings from 12 winters, and is judged on the hidden days of the 33 others.

| What we do with the frozen days | Typical error on them | Mean error on them | 90 % ranges that hold | Warming of the winters, in ten years |
|---|--:|--:|--:|--:|
| Leave them out | 8.8 °C | +7.8 °C | 55 % | 0.51 °C |
| Write down the limit | 5.5 °C | +4.4 °C | 33 % | 0.72 °C |
| Tell the model that they were colder | 2.9 °C | −1.0 °C | 92 % | 1.03 °C |
| Give no reason for any gap | 2.9 °C | −0.6 °C | 95 % | 1.00 °C |
| The truth | | | | 1.07 °C |

What came out:

- **Leaving the frozen days out hides half of the warming**, since the early winters lose the most days. The plain mean of the numbers in the journal hides more than 80 % of it (0.18 °C in ten years).
- **The limit in the likelihood repairs nearly all of it**, with the same readings.
- **The model finds the reason of a gap by itself.** When the journal only has empty lines, it says for 94 % of them correctly if the day was frozen or forgotten.
- **A gap for no reason costs nothing but a reading, but it changes the solver.** The moment form drops a row, the precision form and the filter do less work, and the spectral form needs 72 steps of conjugate gradients instead of one FFT solve.

The seconds in `fits/forms.json` compare a record with gaps to one without, inside of one form. They don't compare the forms, since one is a loop in Python and another calls LAPACK.

| File | What it is |
|---|---|
| `data/` | The temperatures, from `fetch_data.py`, which names the source. No login is needed |
| `fits/winters.json` | Five ways to read the journal: settings, errors, the means of all winters, and four winters day by day |
| `fits/forms.json` | One GP in four forms, on 4,096 days with and without gaps |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/gaps.mjs` | Every figure in one module: what the tutorial's page loads |
| `mercury.js` | The drawing code, without the numbers |
| `model.py` | The GP of a winter, the likelihood of a gap, and expectation propagation |
| `check.py` | The evidence, means and spreads against an exact GP and against two million draws |

```bash
pixi run data-pull --recursive reports/gp-frozen-mercury
pixi run dvc repro reports/gp-frozen-mercury/dvc.yaml      # the fits (about two minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-frozen-mercury/html/gaps.mjs ../pyrox/docs/gp/figures/
```
