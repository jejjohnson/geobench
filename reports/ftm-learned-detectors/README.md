# Learned detectors

The fits and figures of chapter 16 of the methane series in plumax (`docs/methane/`): a network that learns what a plume looks like from simulated gas in real ground, and the test that compares it with the filters of chapters 12 and 13.

| Page | Scripts | Ground | Bench in the browser |
|---|---|---|---|
| 16.1 Implant a plume (`ftm_implant.md`) | `fit_implant.py`, `draw_implant.py`, `implant.js` | the Syrian desert | `methane-implant` |
| 16.2 Train a U-Net (`ftm_unet.md`) | `fit_nets.py`, `fit_trials.py`, `fit_unet.py`, `draw_unet.py`, `unet.js` | eight deserts, tested in Syria | `methane-unet` |
| 16.3 Simulated or real labels (`ftm_labels.md`) | the same nets and trials, `fit_labels.py`, `draw_labels.py`, `labels.js` | eight cities and four scenes with published plumes, tested in Buenos Aires | `methane-labels` |
| 16.4 Filter or network (`ftm_fair.md`) | the same nets and trials, `fit_fair.py`, `draw_fair.py`, `fair.js` | Syria, Buenos Aires, Flevoland | `methane-fair` |

## How a detector is judged

As in `reports/ftm-advanced-filters`: leaks of each size are put into the light of clean ground in a wind of 3 m/s, every zero and every filter is learned again with the leaks in it, and a find is five touching pixels above a line. Each detector gets the line that leaves three, ten or thirty false finds in the clean ground. Its number is the leak that it finds half of the time, with the range of 8 of 10 redraws of the leaks. New here: leaks as puffs in a wandering wind (`ragged`) and with the shapes of published plumes (15 on page 16.1; on the other pages the seven Syrian ones, since some networks learn from the rest), and a second count of false finds on the filter's map upside down, where nothing is gas.

Leaks of one layout mostly stay two pixels apart, but not always: in each of the trials with ragged or published shapes at most one pair of leaks touches, and a find can then count for both. Without that pair the numbers change by 8 % at most, and mostly by less than 3 %.

The networks never see a test scene. The t law has 30 degrees of freedom, which chapter 13 chose on leaks in the same city. The network's size, its rate and the amount of gas that counts as plume were tried by hand on two of the training scenes, held out for that. These tries are not recorded here.

## What it says

Leak found half of the time, kg/h, at ten false finds:

| | filter | t law | t law, blurred | network | it learned on |
|---|---|---|---|---|---|
| desert, ragged leaks | 231 | 183 | 177 | 205 | deserts |
| city, ragged leaks | 581 | 352 | 376 | 190 | cities |
| fields, ragged leaks | 668 | 385 | 324 | 308 | both |
| desert, published shapes | 402 | 295 | 277 | 303 | deserts |
| city, published shapes | 1,187 | 624 | 624 | 353 | cities |

- **At thirty false finds** the network is ahead on all three grounds, at three behind the t law on all three. Its surest false finds in the desert are two faint clouds next to published plumes, 9 and 42 pixels from the outlines, on the side to which the plumes drift as we judge it by eye. We think they are gas.
- **Counted on the map upside down**, at ten: desert 106 against 134 for the blurred t law, city 186 (two more trainings 293 and 226) against 240 for the t law, fields 737 against 563.
- **Three trainings** agree at ten false finds (190, 211, 220 in the city) and not at three (1,090, 510, 494). A network that sees only the filter's map needs 325 in the city and 186 in the desert.
- **Ground:** in the city a network from deserts needs 355, one from cities 190, one from both 228, one from made-up noise 1,190.
- **Teachers,** in the city with published shapes: simulated plumes 353, 16 published plumes 1,142, tight masks 402, half of the plumes without a label 511. At three and at thirty the order is another one. Each of these was trained once.

| File | What it is |
|---|---|
| `fetch_grounds.py` | Reads pieces of 20 scenes from Planet's open data into `ground/`. Not a stage: `ground.dvc` holds what it wrote |
| `grounds.py` | A scene of `ground/` (`Ground`), and the three pictures that a network sees (`look`) |
| `puffs.py`, `published.py` | Ragged leaks (`geobench.worlds.referees.puff_plume` with this report's settings), and the shapes of published plumes |
| `net.py` | The U-Net (`geonnax.unet.UNet`), its tiles, its loss, its training, and how it reads a scene |
| `trials.py` | The judge of chapter 13 with other shapes, which keeps the answer for each leak |
| `nets/<name>.eqx` | The weights of a trained network |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-learned-detectors reports/ftm-matched-filter reports/ftm-full-light
pixi run dvc repro reports/ftm-learned-detectors/dvc.yaml   # about two hours on four cores
cp reports/ftm-learned-detectors/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

The same seed gave the same loss twice on one machine (30 steps). On another machine the weights may differ a little, and the numbers with them, by about as much as two trainings do. To change `ground/`, run `fetch_grounds.py` by hand and then `dvc add` it.

`weight_standardize=False` in `net.py` is there because geonnax 0.0.10 gives standardised weights a spread of one, and an untrained U-Net then returns values near 1e9.

Sources: Tanager-1 core imagery, © Planet Labs PBC, CC BY 4.0, cut and stored in whole numbers here; the plumes and outlines that come with it, by Carbon Mapper; and the sources of `reports/ftm-full-light` for the light model.
