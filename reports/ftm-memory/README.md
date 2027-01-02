# Leaks that remember

The data and figures of chapter 27 of the methane series in plumax (`docs/methane/`): what the past of a site says about its next hour. A daily wave, a memory, a hidden switch, leaks that bring more leaks, a rate that drifts, an emission that wanders between two passes, and what a list of found sites leaves out.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 27.1 Day and season (`ftm_same_hour.md`) | `fit_hour.py`, `draw_same_hour.py`, `same_hour.js` | `methane-same-hour` |
| 27.2 Leaks with memory (`ftm_recharge.md`) | `fit_memory.py`, `draw_recharge.py`, `recharge.js` | `methane-recharge` |
| 27.3 On and off (`ftm_on_and_off.md`) | `fit_switch.py`, `draw_on_and_off.py`, `on_and_off.js` | `methane-on-and-off` |
| 27.4 Leaks that trigger leaks (`ftm_one_sets_off.md`) | `fit_after.py`, `draw_one_sets_off.py`, `one_sets_off.js` | `methane-one-sets-off` |
| 27.5 A rate that drifts (`ftm_drifting_rate.md`) | `fit_drift.py`, `draw_drifting_rate.py`, `drifting_rate.js` | `methane-drifting-rate` |
| 27.6 The emission between overpasses (`ftm_between_passes.md`) | `fit_between.py`, `draw_between_passes.py`, `between_passes.js` | `methane-between-passes` |
| 27.7 Found because it leaked (`ftm_found_leaking.md`) | `fit_found.py`, `draw_found_leaking.py`, `found_leaking.js` | `methane-found-leaking` |
| 27.8 Many sites (`ftm_many_sites.md`) | `fit_many.py`, `draw_many_sites.py`, `many_sites.js` | `methane-many-sites` |

`site_record.py` reads the gas site for every page that uses it, and `landfills.py` the looks at landfills. The report borrows the looks of an aircraft over the Permian from `xev-permian-looks`, whose raw files must be pulled too.

## When can a leak be counted?

The sensors at the gas site see gas, not leaks, and only when the wind brings it. Three choices follow from that, all in `site_record.py` and the section of that name in the settings:

- Two leaks of a machine are one if a leak could be seen for at most five minutes of the pause between them, by the model of the plumes of the study's authors. That leaves 257 of 307.
- A new leak can be told from others only if none is on at any machine, and the last one ended half an hour ago. Only such minutes count as time under watch. Three leaks begin while the joined leak of another machine is still on. They count as leaks, although no time under watch goes with them.
- The same model is *not* used minute by minute to say when a leak could begin: 160 of the 257 leaks begin in minutes for which it says that nothing could be seen.

`fit_after.py` tests this with made sites that have no memory: they are cut by the same model of the wind, and no echo may be found in them. The made records of `fit_drift.py` only have the real hours under watch, without cuts.

| File | What it is |
|---|---|
| `data/site.npz` | 71 days of the gas site by the minute: readings, leaks, rates, and when a leak of each machine could be seen (`fetch_data.py`) |
| `data/landfills.csv` | 1,447 looks of the GHGSat satellites at 151 landfills, with and without a plume (`fetch_data.py`) |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-memory data/raw
pixi run dvc repro reports/ftm-memory/dvc.yaml
cp reports/ftm-memory/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Daniels, Jia and Hammerling 2024, [CMS-durations](https://github.com/wsdaniels/CMS-durations), MIT licence. Dogniaux and others 2025, [Zenodo](https://zenodo.org/records/16641834), CC BY-NC-SA 4.0, which also holds for the figures made from it. Plumes and looks of Cusworth and others 2026, from the Global Airborne Observatory.
