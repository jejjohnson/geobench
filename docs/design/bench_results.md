---
title: "Where bench results live: a structure proposal"
short_title: "Bench results"
label: "design-bench-results"
date: "2026-12-09"
---

J. Emmanuel Johnson · proposal, 9 Dec 2026 · steps 1 to 4 are built (geobench #10, #11, #12; geostack #414); the GeoStack backend is a stage of its own (`kb_geostack`)

The bench that runs the knowledge base's plans against known truth (`kb_bench/`, on this branch) prints its results and saves nothing.
This page proposes where its code goes in this repository, where its results are stored, and how the knowledge base in geostack reads them.

## In short

- **Today a result exists only in a terminal.** The numbers in the knowledge base (`measured_by` on four strategies, `ran` on eight code links) and in `kb_bench/docs/results.md` were copied by hand from log lines.
- **Proposed:** each scenario is a DVC stage that writes a metrics file, committed here. geostack keeps a copy of each file with the commit it came from, and fills `measured_by` from it with a command. A test fails when an entry and its file disagree.
- **The code moves into `src/geobench/`**, in four subpackages named after the four packages GeoBench is planned to split into, so the split later is a move and not a rewrite.
- **Five decisions need your call** (at the end). The one that matters most is how geobench depends on the knowledge base.

## The problem, on one number

The methane flux sentence was run on the scenario `permian_point_source_v1`: a 500 kg/h point source in a 3 m/s wind, seen by a simulated spectrometer.
The baseline variant gave a flux 20.6 % too low.

Where that number lives today:

```text
python -m kbbench run          (geobench, dev, kb_bench/)
   │
   ▼
"baseline: pass (expected pass); flux −20.6 %"   one log line
   │
   │ typed by hand
   ├──► geostack knowledge/kb/…/methane/strategies.yaml
   │       measured_by: relative_error: [-0.21, -0.13]
   └──► geobench kb_bench/docs/results.md
           | baseline | −20.6 % | pass | …
```

Nothing records which commit of the bench, of the knowledge base or of radtrax produced it, or which seed.
If the bench changes, the two copies go stale and nothing notices.
That breaks the rule both repositories share: a number in the docs comes from a pipeline output, never from a one-off session.

## What is there now

| Path | Holds | Lines |
| --- | --- | --- |
| `kb_bench/kbbench/_src/methane.py`, `detection.py`, `mapping.py` | a referee that makes the truth, the observations, the steps of each plan, and the scoring, in one file per application | 1,360 |
| `kb_bench/kbbench/_src/*_geostack.py` | the same steps run by radtrax, plumax, kernellib and gaussx | 350 |
| `kb_bench/kbbench/_src/loading.py` | reads geostack's entries from `$GEOKB_ROOT`, adds the scenarios | 46 |
| `kb_bench/scenarios/*.yaml` | four scenarios, 22 variants | |
| `kb_bench/tests/` | every variant behaves as expected; NumPy and GeoStack agree | |
| `src/geobench/` | the template's example code (`BaselineModel`, `Trainer`, loaders) | |
| `dvc.yaml` | the template's example stages (`preprocess`, `train`) | |

Two things in it decide the design.
The runners ask geostack's knowledge base which plan selection chose, and read settings and unit factors from its entries.
And those entries are read from a checkout named by an environment variable, which nothing pins.

## Proposed layout

```text
geobench/
├─ references/
│  └─ geostack/                    git submodule, pinned; the entries are read from here
├─ src/geobench/
│  ├─ core/                        what a result is
│  │  ├─ record.py                 the metrics of one run, flat, and how to write them
│  │  └─ outcome.py                one variant's verdict
│  ├─ data/                        what makes the truth and the observations
│  │  ├─ referees/                 gaussian_plume.py, random_field.py
│  │  └─ observers/                spectrometer.py, tracks.py, soundings.py
│  ├─ experiment/                  what runs a plan and scores it
│  │  ├─ runners/                  methane_flux.py, plume_detection.py, mapping.py
│  │  ├─ backends/                 numpy.py, geostack.py (radtrax, plumax, …)
│  │  └─ knowledge.py              the one module that reads the knowledge base
│  └─ (suites)                     not code: the scenarios below
├─ configs/scenarios/*.yaml        the four scenarios, unchanged in content
├─ scripts/run_scenario.py         one scenario → its metrics and its plots
├─ dvc.yaml                        one stage per scenario (foreach)
├─ results/
│  ├─ metrics/kb/<scenario>.json   committed (cache: false), flat scalars
│  └─ figures/kb/<scenario>.csv    per-draw values, DVC output
├─ tests/kb/                       the bench's tests, run by the root pytest
└─ docs/
   ├─ design/bench_results.md      this page
   └─ kb/results.md                generated from the metrics files
```

The template's example code in `src/geobench/` and its two example stages are removed.
`kb_bench/` is removed once everything in it has moved.

### Why four subpackages

Superseded on 11 Dec 2026: the four-package plan is dropped, and [What geobench is, and how it is organised](#design-structure) gives the layout that replaces this one.

GeoBench is planned as four packages: core, experiment, data and suites.
Today's code is 1,750 lines, which is too little to split into four distributions, but it already falls into the four.
Naming the subpackages after them now makes the later split a move of folders.

| Planned package | Gets today | Because |
| --- | --- | --- |
| core | the record and the outcome | what every bench writes, whatever it measures |
| data | the referees and the observers | they make the truth and what an instrument sees of it |
| experiment | the runners, the backends, the knowledge base reader | they run a plan and score it |
| suites | the scenarios | they are data, so they stay YAML under `configs/` |

The cost: each runner file is split in three (truth, observation, plan), and their tests follow.

## What a run writes

One DVC stage per scenario:

```yaml
stages:
  kb_scenario:
    foreach: [permian_point_source_v1, empty_and_leaking_scenes_v1, gulf_stream_like_field_v1, basin_xch4_field_v1]
    do:
      cmd: python scripts/run_scenario.py ${item}
      deps:
        - scripts/run_scenario.py
        - src/geobench
        - configs/scenarios/${item}.yaml
        - configs/knowledge_base.yaml
        - pixi.lock
      metrics:
        - results/metrics/kb/${item}.json:
            cache: false
      plots:
        - results/figures/kb/${item}.csv
```

The metrics file is a flat dict of scalars, as both repositories' rules ask, one key per variant and quantity:

```json
{
  "baseline.relative_error": -0.206,
  "baseline.passed": 1,
  "baseline.as_expected": 1,
  "wind_estimate_low_by_30pct.relative_error": -0.444,
  "wind_estimate_low_by_30pct.passed": 0,
  "wind_estimate_low_by_30pct.as_expected": 1,
  "draws": 8,
  "relative_error.min": -0.21,
  "relative_error.max": -0.13
}
```

What produced it is recorded by what already pins it, so the file carries no commits of its own:

| What | Pinned by |
| --- | --- |
| the bench's code and the scenario | `dvc.lock`, which hashes every dep |
| radtrax, plumax and the other libraries | `pixi.lock`, a dep of the stage |
| the knowledge base's entries and selection | the `references/geoknowledge` submodule, whose commit is written in `configs/knowledge_base.yaml`, a dep of the stage (DVC does not hash folders inside a submodule reliably) |
| the seeds | the scenario file |
| all of it together | the geobench commit that holds `dvc.lock` and the metrics file |

So one geobench commit is the whole provenance of every number.
`dvc repro` reruns only the stages whose deps changed, and `dvc metrics diff` shows what moved.

## How the knowledge base reads it

Since 12 December 2026 the knowledge base lives in [geoknowledge](https://github.com/jejjohnson/geoknowledge), at the root of that repository, and the steps below run there; they first ran in geostack's `knowledge/` folder.

```text
geobench, commit c
  results/metrics/kb/permian_point_source_v1.json
        │
        │ python -m geokb evidence --geobench <geobench checkout>
        ▼
geoknowledge evidence/geobench/permian_point_source_v1.json
  {"source": {"repo": "jejjohnson/geobench", "commit": c, "path": …},
   "metrics": {…the file, unchanged…}}
        │
        │ the same command
        ▼
measured_by on ime_flux:
  - scenario: permian_point_source_v1
    evidence: geobench/permian_point_source_v1.json
    relative_error: [-0.21, -0.13]
```

- geostack keeps a copy, because its tests must run offline and its CI does not check out geobench.
- The numbers in `measured_by` are filled by the command, never typed.
- A test in geostack fails when an entry's numbers differ from its evidence file, or when an entry cites a file that does not exist.
- The browser's "Were run" and "Have a measured result" bars count only entries with an evidence file.

The four `measured_by` records and eight `ran` records that exist today are the first to go through this.
If a rerun gives other numbers than the hand copies, the copies were wrong and the rerun wins; the pull request says which changed.

## Decisions

### 1. How geobench depends on the knowledge base

The runners ask the knowledge base two things: which plan selection chose for a sentence, and the settings and unit factors its entries hold.

A was taken, with geostack as the submodule; when the knowledge base moved to geoknowledge (12 December 2026), the submodule followed it, to `references/geoknowledge`, and geostack stays a submodule for the commits of the GeoStack libraries.

| | A: submodule (proposed) | B: the scenario names its plan | C: as today |
| --- | --- | --- | --- |
| How | geostack is a submodule under `references/`, as the libraries are in geostack; `geokb` is installed from it | the scenario lists the plan and every setting it uses; geobench never imports `geokb` | `geokb` from a git branch, the entries from `$GEOKB_ROOT` |
| The entries a result used | pinned by the submodule commit | written in the scenario | not recorded |
| A change of selection | reruns the stage (the entries are a dep) | does not rerun; a test in geostack reports the scenario stale | not noticed |
| Coupling | geobench depends on geostack | none at run time | geobench depends on an unpinned checkout |
| Work | small | large: every runner stops reading entries | none |

I recommend A now and B later.
A makes today's results reproducible with little change.
B is the cleaner end state, since a bench should measure a plan it was given and not choose one, but it rewrites how every runner gets its settings, which is a second piece of work.
What speaks against A: geostack is a large repository with submodules of its own, and only `knowledge/` is needed (a shallow, non-recursive submodule keeps it small).

### 2. Hydra for the scenarios

The template puts every setting in Hydra configs.
A scenario is not a set of hyperparameters: it is a truth, an instrument and a list of variants, read whole, and nothing is swept.

I recommend plain YAML under `configs/scenarios/`, a DVC dep of its stage, and a `cyclopts` script, as both repositories' house style asks for scripts.
What speaks against it: it is an exception to the template's rule, and the first sweep over a scenario (eight noise seeds, say) would want Hydra multirun.

### 3. One package or four now

Decided on 11 Dec 2026: one package, and no split later; the engine goes to pipekit-evaluate ([Structure](#design-structure), decision 2).

I recommend one package with four subpackages (above).
Four distributions now would mean four `pyproject.toml` files, four sets of extras and a workspace for 1,750 lines.

### 4. The template's example code

`BaselineModel`, `TransformerModel`, `Trainer`, the loaders and the `preprocess` and `train` stages are the template's placeholders.
I recommend removing them on this branch, with the tests that cover them, as the template's own adoption step asks.
What speaks against it: it touches files the adoption PR (#6) just wrote, and could be its own PR.

### 5. Where `results.md` comes from

Today it is prose written by hand: tables, and what the numbers say.
I recommend generating the tables from the metrics files and keeping the prose by hand, with each figure in the prose written as a reference the build checks.
What speaks against it: the prose can still state something the numbers no longer show; only the tables are guaranteed.

## Steps, each a pull request

1. **Restructure.** Move `kb_bench/` into the layout above, add the submodule, remove the template's examples, run the root tests. No result changes.
2. **Write results.** `scripts/run_scenario.py`, the DVC stages, the first `dvc repro`, and `dvc.lock` and the four metrics files committed.
3. **Read them in geostack.** `knowledge/evidence/`, `python -m geokb measured`, the test, and the existing `measured_by` and `ran` records replaced by what the files say. (Since geostack #424 the records are `exercised_in` pointers and the command is `python -m geokb evidence`; the numbers stay in the files.)
4. **Generate the tables** of `docs/kb/results.md`.
5. **Later, decision 1B.** Scenarios name their plan; geobench stops importing `geokb`.

## What the first run found

The first `dvc repro` wrote the four metrics files in under a minute, and every variant of every scenario behaved as expected.
The numbers the knowledge base had copied by hand came back exactly, because the runs use the same seeds:

| Measured | Hand copy | Metrics file |
| --- | --- | --- |
| IME flux, baseline error over 8 seeds | −0.21 to −0.13 | −0.2057 to −0.1344 |
| Cross-section flux, the same | −0.18 to −0.06 | −0.1779 to −0.0640 |
| Peak test, detection rate at 25, 30, 40, 50, 60 kg/h | 0.01, 0.09, 0.46, 0.89, 1.0 | the same |
| Group test, the same | 0.11, 0.30, 0.79, 0.98, 1.0 | the same |

## The GeoStack backend as a stage

The GeoStack backend runs the same scenarios with radtrax, plumax, kernellib and gaussx doing the steps the knowledge base links them to.
Its libraries live in a pixi environment of their own, `geostack`, with its own solve group, so the NumPy runs stay light.
Each library is installed from git at the commit the pinned geostack holds for its submodule: the `dependency-overrides` in `pyproject.toml` are geostack's table of submodule paths written as git sources, and `tests/kb/test_record.py` fails when a commit there and geostack's disagree.
One geostack commit therefore pins the code that runs it, and one geoknowledge commit the knowledge base and its selection; `configs/knowledge_base.yaml` holds both.

```yaml
  kb_geostack:
    foreach: [permian_point_source_v1, gulf_stream_like_field_v1, basin_xch4_field_v1]
    do:
      cmd: pixi run -e geostack python scripts/run_scenario.py ${item} --backend geostack
      metrics:
        - results/metrics/kb/geostack/${item}.json:
            cache: false
      plots:
        - results/figures/kb/geostack/${item}.csv
```

Only the runners with a GeoStack backend are in the list: the detection runner has none yet.
The metrics have the same keys as the NumPy ones, under a `geostack/` folder, so the knowledge base copies them with the rest and its `ran` records name them as evidence.

The first run, at geostack 20d9099:

| Scenario | Variants as expected | Against the NumPy notation |
| --- | --- | --- |
| `permian_point_source_v1` | 7 of 7 | baseline error over 8 seeds −0.2118 to −0.1463 (IME) and −0.2193 to −0.0857 (cross-section), against −0.2057 to −0.1344 and −0.1779 to −0.0640 |
| `gulf_stream_like_field_v1` | 5 of 5 | every number the same to 1e-6 |
| `basin_xch4_field_v1` | 5 of 5 | every number the same to 1e-6 |

The two backends differ on the methane plume because plumax keeps every connected group above a minimum area, measures the plume length differently and reads each transect by interpolation (the `differs` of each implementation entry); the mapping step is the same estimate written as a conditional.

## The boundary with the knowledge base

The knowledge base in geoknowledge is a language: what methods are, what their names hide, when they apply and how they chain; its contents are true by definition, derivation or citation.
The bench is an experiment: it chooses a truth, simulates what an instrument would see, runs the plan the knowledge base selected and scores it; its results are true of the world it built, at that world's realism, and no further.
geoknowledge's knowledge base design sets the rules from its side, under ["The knowledge base and the bench"](https://github.com/jejjohnson/geoknowledge/blob/main/docs/design/knowledge_base.md); from this side they read:

1. **The bench defines no method.** A step the bench needs and the knowledge base lacks is a gap there (or in a library), filed there, not a function written here.
2. **The bench never writes into the knowledge base.** It reads the entries and the selection from the `references/geoknowledge` submodule; geoknowledge copies the committed metrics files on its side.
3. **A bench number never overrules a claim on its own.** It enters the knowledge base's encyclopedia as a claim labelled with its scenario and realism; a claim changes when a researcher reviews the evidence.
4. **The bench keeps its own progress.** What it has tested (scenarios per sentence, rungs of realism climbed, strategies exercised) is this repository's results page, not the knowledge base's board.
5. **Every result carries its realism.** Today's scenarios sit on the first rung, a referee (a steady Gaussian plume, a linear spectrometer with white noise); the next rungs are an independent model (real scenes with injected plumes, full radiative transfer, puff or LES plumes) and real truth (controlled releases).

## Open questions

- The scenarios carry `seed: 0`. Eight noise draws are run for some of them today; should the seeds be a list in the scenario, so the spread over draws is part of the record?
- ~~Should the measured numbers overrule what an entry declares only for the plan they measured, or also inform the declared cost of each step?~~ Answered on 10 Dec 2026: neither. Selection ranks on declared claims, and a bench number is shown beside a plan as a claim with its realism (rule 3 above); geostack built it in [#424](https://github.com/jejjohnson/geostack/pull/424), and the knowledge base's records became pointers (`exercised_in`: scenario, realism, evidence file) that hold no number.
