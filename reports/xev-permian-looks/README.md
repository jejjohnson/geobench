# Methane sources that are looked at now and then

The fits and figures of chapter 20 of the extremes series in pyrox: 20.1 "Small leaks go unseen" (`docs/xtreme/xev_detection.md`), 20.2 "A source that switches on and off" (`xev_on_off.md`), 20.3 "What the overpasses let through" (`xev_overpasses.md`), 20.4 "Many sources at once" (`xev_panel_filter.md`) and 20.5 "Is it on now?" (`xev_is_it_on.md`).

The record is `data/raw/permian_looks`: 497 methane sources of the Permian Basin that an aircraft looked at 3,048 times in 13 flights of spring 2024, with a plume in 1,298 of these looks. 20.3 also takes the scenes of Sentinel-2 and Landsat of 2024 over one place amid the sources, with their clouds, from the open Earth Search catalogue.

## What came out

Ranges are 90 %.

**20.1, which leaks are seen.** From 753 pairs of looks at one source, some nine minutes apart: when one look saw a plume, the other one did in 76 % of the cases (78 % of the plumes with a rate).

- In a wind of 3 m/s the chance is half of its best at 49 kg/h (31 to 66). The line rises with the wind to the power 1.4 (1.0 to 2.0). The sizes alone, in 19.2, had said 193.
- 78, 62 and 36 % of all leaks are seen in 2, 4 and 8 m/s.
- This line explains the fewer plumes in strong wind, and only a part of why they're larger.

**20.2, one switch for every source.** On for 42 % of the time (34 to 48), in spells of 9.6 days (7.4 to 12.2). Without the condition that a source is on the list only if it was seen, it would be 66 %. On 40 made records the fit finds the truth. But the switch fails on the record: 58 % of the looks see the source again more than five days after a sighting, where it says 34 % (28 to 40).

**20.3, satellites and clouds.** In 2024 Sentinel-2 flew over 72 times, with 28 % cloud on average and 30 days at most without a mostly clear sky.

- It sees 2 % of leaks that last 3.3 hours on average, and 85 % of those that last 28 days. With Landsat: 3 and 90 %.
- In 200 made years with 0.5 events a day, counting gives 0.07 and the corrected rate 0.48 (0.34 to 0.65).
- With only one look in half a day, the flickering sources of 20.4 seem to last 24 hours (14 to 33) at a time in place of 3, whatever the prior. With one look in four days the answer follows the prior, from 4 to 40 hours. The share of the time that they're on hardly changes (16 and 17 % in place of 13).

**20.4, several kinds of source.** Two kinds gain 94 nats (62 to 126) over one on hidden parts of the basin, a third one 20 (6 to 33) more, and a grid of 35 kinds 32 (18 to 47) over two.

- A quarter of the sources (19 to 33 %) are on for 83 % of the time and carry two thirds of the methane. The others are on for 14 % of the time, in spells of about three hours.
- After more than five days the kinds say that 40 % are seen again. It's still 58 % in the record.

**20.5, is it on now?** 1,712 looks after a first sighting, forecast from the looks before them by models that saw other parts of the basin.

- Brier scores: a regression made for this question 0.170, many kinds of switch 0.173, two kinds 0.177, "as in the last look" 0.187, one kind 0.193, the share so far 0.197.
- An hour after the third empty look in a row, a source that was seen once before is on with a chance of 11 % in 2 m/s, and 54 % in 8 m/s.
- For the order of the visits on the last day the simple rules are as good as the model.

## Files

| File | What it is |
|---|---|
| `looks.py` | The looks, the pairs of looks, and the clock |
| `chain.py` | The switch with its sizes and its line of sight, for one kind or many, and the search for the best one |
| `drawing_lots.py` | Draws around the best fit, weighed by how likely they are |
| `fit_pairs.py` → `fits/pairs.json` | 20.1: the line from the pairs, and the sizes and the pace of all leaks |
| `fit_on_off.py` → `fits/on_off.json` | 20.2: one switch, with and without the list |
| `fit_on_off_study.py` → `fits/on_off_study.json` | 20.2: the same fit on made records |
| `fit_kinds.py` → `fits/kinds.json` | 20.4: one, two, three and many kinds, scored on hidden parts of the basin. Four minutes |
| `fetch_overpasses.py` → `data/overpasses.json` | 20.3: the scenes of the two satellites |
| `fit_schedule.py` → `fits/schedule.json` | 20.3: the chance to be seen, made years, and the switch with fewer looks. Four minutes |
| `fit_now.py` → `fits/now.json` | 20.5: the next look from the ones before it, against simple rules |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |
| `check_looks.py` | The numbers by another way. Run by hand |

Run it from the root of the repository: `pixi run dvc repro reports/xev-permian-looks/dvc.yaml`. The settings are in `configs/reports/xev-permian-looks.yaml`.
