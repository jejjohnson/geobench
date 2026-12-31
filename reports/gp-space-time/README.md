# Space × time

The data, fits and figures of tutorial 4.3 of the GP series in pyrox (`docs/gp/gp_spacetime.md`): 60 days of sea level south of Africa, where the Agulhas loses its rings, from 10,174 readings of seven altimeters. The sea is a Matérn field on a lattice that forgets from step to step, so its precision is a Kronecker product of two sparse ones, and every satellite pass has an offset of its own. 14,700 nodes are solved exactly.

What came out:

- The range is 202 km and the memory 6.2 days. The offset of a pass is 0.4 cm, next to a noise of 2.7 cm.
- Each satellite predicted from the other six: 5.8 cm, against 8.3 cm for one map from the ten days around the pass and 9.8 cm for one from three days. Space × time is the best for every satellite. The offsets change nothing.
- 93 % of the hidden readings are inside two error bars, so the bars are slightly too small.
- The drift of the rings is not the reason for the short memory: on a lattice that travels at a steady speed the score gains at most 65 nats (1.5 km a day to the north), and the memory stays between 5 and 6.3 days.
- One score takes 0.8 s on one core. The dense factor alone takes 5.1 s.

| File | What it is |
|---|---|
| `data/heights.csv` | Sea level anomaly along the tracks (cm), five readings in one, with the satellite, the pass and its day |
| `data/counts.json` | How many readings and passes each satellite had before that |
| `fits/settings.json` | The settings with the highest score |
| `fits/cost.json` | What a score, the maps and a dense factor cost on one core |
| `fits/maps.npz` | The mean and the standard deviation at every node and step |
| `fits/offsets.csv` | The offset of every pass |
| `fits/memory.csv` | The best score at a row of fixed memories |
| `fits/hidden.csv`, `hidden_passes.csv` | Every satellite predicted from the others by four models: the scores, and every reading |
| `fits/drift.csv` | The same model on a lattice that travels at a steady speed |
| `fits/entries.csv` | The entries of the precision and of its factor, for different orders of the nodes |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/spacetime.mjs` | Every figure in one module: what the tutorial's page loads |
| `spacetime.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The lattice, the exact solve step by step, its score, maps, error bars and offsets |
| `check.py` | Compares `model.py` with dense matrices on a small case; run it after a change there |
| `in_pyrox.py` | One score with pyrox-lgm, which agrees to all the digits; run by hand in an environment that has it |
| `fetch_sea.py` | How `data/` was made, from Copernicus Marine, without an account |

```bash
pixi run data-pull --recursive reports/gp-space-time
pixi run dvc repro reports/gp-space-time/dvc.yaml      # the fits (about 40 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-space-time/html/spacetime.mjs ../pyrox/docs/gp/figures/
```
