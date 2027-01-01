# Plume segmentation

The fits and figures of chapter 17 of the methane series in plumax (`docs/methane/`): from a map that says how much each pixel looks like methane to a mask of the plume.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 17.1 Smooth first (`ftm_smooth.md`) | `smoothers.py`, `fit_smooth.py`, `draw_smooth.py`, `smooth.js` | `methane-smooth` |
| 17.2 One threshold (`ftm_one_threshold.md`) | `fit_one_threshold.py`, `draw_one_threshold.py`, `one_threshold.js` | `methane-one-threshold` |
| 17.3 Two thresholds (`ftm_two_thresholds.md`) | `fit_two_thresholds.py`, `draw_two_thresholds.py`, `two_thresholds.js` | `methane-two-thresholds` |
| 17.4 Pieces (`ftm_pieces.md`) | `fit_pieces.py`, `draw_pieces.py`, `pieces.js` | `methane-pieces` |
| 17.5 Morphology (`ftm_morphology.md`) | `fit_morphology.py`, `draw_morphology.py`, `morphology.js` | `methane-morphology` |
| 17.6 Plumes that touch (`ftm_touching.md`) | `fields.py`, `fit_touching.py`, `draw_touching.py`, `touching.js` | `methane-touching` |
| 17.7 Level sets (`ftm_level_sets.md`) | `fit_level_sets.py`, `draw_level_sets.py`, `level_sets.js` | `methane-level-sets` |
| 17.8 A wind cone (`ftm_wind_cone.md`) | `fields.py`, `fit_wind_cone.py`, `draw_wind_cone.py`, `wind_cone.js` | `methane-wind-cone` |
| 17.9 From probabilities to masks (`ftm_network_masks.md`) | `logits.py`, `fit_network_masks.py`, `draw_network_masks.py`, `network_masks.js` | `methane-network-masks` |
| 17.10 One mask for each plume (`ftm_one_each.md`) | `crowd.py`, `fit_crowd.py`, `fit_one_each.py`, `draw_one_each.py`, `one_each.js` | `methane-one-each` |
| 17.11 Score masks (`ftm_score_masks.md`) | `scores.py`, `fit_score_masks.py`, `draw_score_masks.py`, `score_masks.js` | `methane-score-masks` |
| 17.12 Neighbours agree (`ftm_neighbours.md`) | `neighbours.py`, `fit_neighbours.py`, `draw_neighbours.py`, `neighbours.js` | `methane-neighbours` |
| 17.13 Ensembles (`ftm_ensemble.md`) | `fit_members.py`, `logits.py`, `fit_ensemble.py`, `draw_ensemble.py`, `ensemble.js` | `methane-ensemble` |
| 17.14 Excursion sets (`ftm_excursion.md`) | `excursion.py`, `fit_excursion.py`, `draw_excursion.py`, `excursion.js` | `methane-excursion` |

`fit_shown.py` cuts out the leaks that several pages show, and `masks.js` holds the drawing that they share.

## How a mask is judged

`worlds.py` puts 24 ragged leaks at a time into the light of the Syrian desert, or of Buenos Aires, with the referee of chapter 16, and filters each scene again. So every pixel of gas is known. A pixel belongs to the plume if it has more than 0.2 noises of gas.

- **The same promise.** Every method may draw ten pieces of five touching pixels or more in the clean ground (282 km² of desert, 104 km² of city).
- **Choose, then judge.** Settings are chosen on 48 practice leaks of each size and judged on 144 others. Three pages compare settings on the judged leaks themselves, and say so: 17.1 shows total variation at a weight of 1, 17.4 compares smallest areas and gaps, and 17.8 gives each width of the cone its best of four low lines. The lines that keep the promise come from the same clean ground that the leaks are put into.
- **Overlap.** The true pixels that were drawn over those that are true or drawn, with zero for a missed leak. A piece that was mostly there without our leaks is not a find.

The wind of 17.8 is the true mean direction of each plume's gas, which is better than any weather model gives.

The networks never saw either scene. Trained on another machine, they may come out slightly different, and the numbers with them. `member_4` to `member_8` repeat chapter 16's `desert` from other starts, with other leaks.

`worlds/` and `logits/` are large and take minutes, so DVC makes them again and doesn't push them.
