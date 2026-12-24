---
title: "What geobench is, and how it is organised"
short_title: "Structure"
label: "design-structure"
date: "2026-12-11"
---

J. Emmanuel Johnson · decided 11 Dec 2026 (decisions 1 to 3 in the morning, 4 and 5 later that day) · `worlds/` and `kb/` are built; `suites/`, `scorer/` and `core/card.py` wait for their first file

Three design pages describe GeoBench, and each describes something different.
This page records what geobench is, what it owns and what it leaves to other repositories, and how its folders follow from that.
The five decisions at the end were taken on 11 Dec 2026.

## In short

- **geobench is a bench for experiments on methods.** It builds a world with a known truth, simulates what an instrument sees of it, runs methods on the observations and scores them. The knowledge base in geostack is its first user: it supplies the plans that are run, and it reads back the results.
- **It stays one repository and one package.** The generic machinery (the contract, the cell, the scorers, the contrasts and the error budget) belongs to pipekit-evaluate. geobench holds what is specific to comparing methods: the worlds, the cards, the wiring and the record of every run.
- **The code is organised by user and by suite**, so the files of a new card go in one place.
- **MethaneBench stays here** until the paper needs an anonymised repository. Its scorer imports nothing from the stack, so the move is a copy.

## Three designs, one repository

| Design | What GeoBench is there | Its unit | Where it says the code lives |
| --- | --- | --- | --- |
| [GeoBench lens](https://github.com/jejjohnson/geostack/blob/main/docs/lenses/geobench.md) (1 Dec) | the theory and protocol of experiments on methods | a card, a protocol fixed before anything runs, scored over a cube of cells | a uv workspace of four packages (`geobench-core`, `-data`, `-experiment`, `-suites`) on pipekit-evaluate |
| [Report 15](https://github.com/jejjohnson/geostack/blob/main/docs/reports/15_benchmarking.md) | a frozen, hashed contract that anyone can run | `BenchmarkContract` | pipekit-evaluate, with no new package |
| [MethaneBench](https://github.com/jejjohnson/geostack/blob/main/docs/applications/methanebench.md) (10 Dec) | the Sources suite made concrete for methane: a dataset, a scorer and a paper | the cards of the methane chain | a repository of its own, anonymised |
| [Where bench results live](#design-bench-results) (9 Dec) | the bench that tests the knowledge base's plans | a scenario at the referee rung | `src/geobench/`, in subpackages named after the lens's four packages |

Each was right about its own part.
They disagreed on two points.
The lens put the card schema and the contract hash in `geobench-core`, whereas Report 15 put the contract in pipekit-evaluate.
And the code took the lens's package names (`core`, `data`, `experiment`) for contents that are not what those packages were planned to hold: `data/` holds truth generators, not the recipes for real data that the lens's `geobench-data` holds.

## The words

The knowledge base and the lens describe the same things in different words.
This repository uses the lens's words, and keeps the knowledge base's words where the knowledge base reads them.

| Word | Means | The knowledge base's word |
| --- | --- | --- |
| **world** | what makes the truth and the observations: a referee (a Gaussian plume, a random field) and an observer (a spectrometer, altimeter tracks, soundings) | referee and observer |
| **scenario** | one world, configured, with its variants: a YAML file under `configs/scenarios/` | scenario |
| **card** | a question, its references, its scores and its baselines, fixed before anything runs; a card is scored on one or more scenarios | none |
| **rung** | how real a world is | realism |
| **user** | something that brings methods to a card and reads the results; the knowledge base brings the plan its selection chose | none |
| **backend** | the code that runs a plan's steps: NumPy, or the GeoStack libraries | none |

The knowledge base's three rungs of realism sit on the lens's twin ladder.

| The knowledge base's rung | The lens's rungs | Today |
| --- | --- | --- |
| `referee` | identical twin: the world the method assumes | `permian_point_source_v1`, `empty_and_leaking_scenes_v1` |
| `independent_model` | fraternal twin (another model makes the truth) and hybrid (a simulated signal in real data) | none |
| `real_truth` | observed intervention (controlled releases) and independent data | `florida_current_gaps_v1` (days of the record withheld: the same instrument, so not independent); the five `madrid_*` scenarios (later decades of one station's record); the three `spain_*` scenarios (parts of a network of stations) |

The two mapping scenarios, `gulf_stream_like_field_v1` and `basin_xch4_field_v1`, sit below the ladder, at `toy`: their truth is a random field whose covariance the method is given exactly, so they test the statistics of the mapping and nothing of the physics.

The worlds here are written independently of the code under test.
`gaussian_plume.py` is not plumax's plume, on purpose: a truth made by the code under test is the inverse crime, and scores nothing but the inference.

## Layout

```text
geobench/
├─ src/geobench/
│  ├─ core/                        what a result is: record.py; card.py when cards are written
│  ├─ worlds/                      the truth and the observations (today's data/)
│  │  ├─ referees/                 gaussian_plume.py, random_field.py
│  │  └─ observers/                spectrometer.py, tracks.py, soundings.py
│  ├─ suites/                      the cards, one folder per suite
│  │  ├─ sources/                  atm.ch4.emission, atm.ch4.detect, atm.ch4.map
│  │  └─ ocean/                    ocn.ssh.map
│  ├─ kb/                          the knowledge base as a user (today's experiment/)
│  │  ├─ knowledge.py              the only module that imports geokb
│  │  ├─ runners/                  a selected plan, run on a scenario
│  │  └─ backends/                 numpy/, geostack/
│  └─ scorer/                      MethaneBench's scorer, when it is written; no stack imports
├─ configs/
│  ├─ scenarios/*.yaml             unchanged, plus a card: field
│  └─ knowledge_base.yaml          the geostack commit
├─ results/metrics/
│  ├─ kb/                          what the knowledge base's runs wrote; geokb reads this path
│  └─ <suite>/<card>/              card runs, when there are cards
├─ references/geoknowledge/        the knowledge base, pinned
├─ references/geostack/            the GeoStack libraries' commits, pinned
└─ tests/                          kb/, suites/, and the scorer's import test
```

| Folder | Owns | Imports | Never imports |
| --- | --- | --- | --- |
| `core/` | the record of a run; later the card schema, built on pipekit-evaluate's contract | pipekit-evaluate | geokb, any suite, any library under test |
| `worlds/` | referees and observers | NumPy, SciPy, einx | geokb, any library under test |
| `scores/` | the diagnostics of the maps a scenario saves, the errors by place and whether the stated ones are right, and the rules that turn scores into a verdict, of which `kb/` uses the margin (built 23 Dec 2026) | `core`, `worlds`, the NumPy steps of `kb/backends/`, and diagnostix, no other library of the stack | geokb, any suite |
| `figures/` | writing light figures, HTML pages that hold their data and PNGs in 256 colours (built 23 Dec 2026); `standard/`, the [standard plots](#design-standard-plots) (built 24 Dec 2026) | NumPy, SciPy, matplotlib and Pillow | everything else in the repository |
| `suites/<suite>/` | the cards of one suite: which scenarios, which references, which scores, which baselines | `core`, `worlds`, the libraries that own a forward model or an oracle | geokb |
| `kb/` | reading the knowledge base, running a selected plan, the backends of its steps | `core`, `worlds`, the rules of `scores/`, geokb, and the GeoStack libraries in the `geostack` environment | the suites |
| `scorer/` | scoring prediction files on disk for MethaneBench | NumPy, xarray, a Parquet or Zarr reader | anything else in the repository or the stack |

Two folders of today keep their place for the knowledge base's sake.
`configs/scenarios/` stays where it is, because the knowledge base names scenarios and the name is all it holds.
`results/metrics/kb/` stays where it is, because `python -m geokb evidence` reads that path; it is the knowledge base's output folder, one user's results, and not the bench's only one.

There are no empty folders: `suites/` and `scorer/` appear with their first file, and a suite appears with its first card.
The calibration suite, whose oracles are exact, is the lens's first and has no folder until it has a card.

## The knowledge base as a user

The five rules of [the boundary with the knowledge base](#design-bench-results) stand: the bench defines no method, never writes into the knowledge base, and every result carries its rung.
What changes is where the knowledge base sits in the code.
Today the runners are the bench, and they ask the knowledge base which plan to run.
After the restructure a card says what is asked and how it is scored, and the knowledge base is one source of methods for it, beside baselines and other users.

```{mermaid}
flowchart TD
  KB["knowledge base (geostack)<br/>a selected plan per sentence"] -->|plans| U["kb/<br/>runs a plan with a backend"]
  U -->|methods| C["suites/<br/>cards: question, references, scores, baselines"]
  W["worlds/<br/>referees and observers"] -->|truth and observations| C
  C -->|cells| E["pipekit-evaluate<br/>contract, cell, scorers, report"]
  C -->|metrics files| R["results/metrics/"]
  R -.->|evidence, after review| KB
```

Decision 1B of [Where bench results live](#design-bench-results), where a scenario names its plan and geobench stops importing geokb, stays a later step and fits this layout: only `kb/` would change.

## Decisions

### 1. A bench for methods, with the knowledge base as a user

geobench tests methods on worlds with a known truth, for any user.
The knowledge base was its first user and remains one.
So the folders are named after the bench's own parts (worlds, suites, cards) and the knowledge base's code sits in `kb/`.

### 2. One package, with the engine in pipekit-evaluate

The four-package workspace of the lens is dropped.
The contract, the cell, the scorers, the bootstrap contrasts and the error budget go to pipekit-evaluate, as Report 15 decided, so `geobench-core` would have held almost nothing.
geobench is an experiment repository, not a library: nothing installs it, so the name it shares with GEO-Bench on PyPI does not matter.
A piece that other repositories need goes upstream to the library that owns it, not into a second distribution here.

### 3. MethaneBench stays here until it must be anonymised

Its cards go in `suites/sources/`, its data is generated here by DVC stages from pinned commits of plumax and radtrax, and its scorer is `scorer/`.
A test fails when anything in `scorer/` imports a module outside its allowed list, so the scorer can be copied out whole.
When the paper needs an anonymised repository, the scorer, the card files and the frozen data are copied there, so none of them may carry the stack's names.

## Steps, each a pull request

1. **This page.** [Where bench results live](#design-bench-results) points here for the layout, and the lens and MethaneBench pages in geostack are updated to match (a geostack pull request).
2. **Restructure, no result changes (done).** `data/` becomes `worlds/` and `experiment/` becomes `kb/`; each scenario gains a `card:` field. `dvc repro` reruns every stage and `dvc metrics diff` shows nothing.
3. **The first card.** `core/card.py` on pipekit-evaluate's contract once it exists (Report 15, A1), and the first card under `suites/` with the knowledge base's plan as one of its methods and a floor and a bar as baselines.
4. **MethaneBench's scorer** in `scorer/`, with its import test, by MethaneBench's milestone M1.

### 4. Scoring code is written in pipekit-evaluate and copied at the freeze

The scorer may not import pipekit-evaluate, yet pipekit-evaluate is where scorers belong.
So the scoring functions are written and tested in pipekit-evaluate, and copied into `scorer/` when MethaneBench's data is frozen, with a test that the copy and the original give the same numbers on the same prediction files.
Only the frozen copy has to stand alone, so only it pays for the duplication.

### 5. A scenario's id is unique across the repository

A card has ids like `atm.ch4.emission`, and a scenario keeps an id like `permian_point_source_v1` that no other scenario has, whichever card it belongs to.
The knowledge base's `exercised_in` pointers and its evidence files name a scenario by its id alone, so an id scoped by its card would break them.
A scenario names its card in its `card:` field; the card does not rename it.
