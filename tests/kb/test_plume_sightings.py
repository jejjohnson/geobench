"""The chance that a leak seen once is seen again: the reader of the looks, the on-off
chain, and the runner on leaks whose rates of switching are known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geobench.kb import knowledge
from geobench.kb.backends.numpy import switching
from geobench.kb.runners import plume_sightings
from geobench.worlds.observers.looks import NextLooks, read_next_looks


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
STARTS = [(0.9, 0.5, start) for start in (1.0, 10.0, 100.0)]
LIMITS = [(0.01, 0.999), (0.01, 0.999), (0.1, 1000.0)]
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)


def _source(grouped: str, scenes: list[str | None], plumes: list[str]) -> dict:
    return {
        "id": f"CH4_1B2_{grouped}_-103.5_32.2?b=",
        "geometry": {"type": "Point", "coordinates": [-103.5, 32.2]},
        "properties": {
            "observation_scenes_names": [s and f"0000:{s}" for s in scenes],
            "plume_ids": plumes,
        },
    }


@pytest.fixture
def record(tmp_path):
    a, b, c, d = (
        "GAO20240501t150000p0000",
        "GAO20240501t163000p0000",
        "GAO20240503t163000p0000",
        "GAO20240504t163000p0000",
    )
    # out of order, with a scene that has no name; the plume of c is one the authors hid
    near = _source("250m", [c, None, b, a, d], [f"{a}-A", f"{b}-A", f"{b}-B", f"{c}-A"])
    far = _source("500m", [a, d], [f"{a}-A"])
    listed = {"features": [near, far]}
    (tmp_path / "sources_2024_perm.json").write_text(json.dumps(listed))
    (tmp_path / "plume_download_1.csv").write_text(
        f"plume_id,status\n{a}-A,publish_ready\n{b}-A,valid\n"
    )
    (tmp_path / "plume_download_2.csv").write_text(
        f"plume_id,status\n{b}-B,valid\n{c}-A,hidden\n"
    )
    return tmp_path


def test_only_looks_that_follow_a_sighting_are_read(record):
    looks = read_next_looks(record, 250, ["publish_ready", "valid"])
    # a to b, then b to c; nothing starts at c, whose only plume was hidden
    assert looks.hours.tolist() == [1.5, 48.0]
    assert looks.seen.tolist() == [1.0, 0.0]
    assert looks.looks_so_far.tolist() == [1.0, 2.0]
    assert looks.sightings_so_far.tolist() == [1.0, 2.0]
    assert looks.longitudes.tolist() == [-103.5, -103.5]
    assert looks.latitudes.tolist() == [32.2, 32.2]


def test_a_hidden_plume_counts_once_its_mark_is_kept(record):
    looks = read_next_looks(record, 250, ["publish_ready", "valid", "hidden"])
    assert looks.seen.tolist() == [1.0, 1.0, 0.0]


def test_the_coarser_grouping_is_read_by_itself(record):
    looks = read_next_looks(record, 500, ["publish_ready", "valid"])
    assert looks.hours.tolist() == [73.5]


def _switching_leaks(
    seed: int,
    shares: tuple[float, ...] = (0.4,),
    waits: tuple[float, ...] = (0.5, 5.0, 30.0),
    sources: int = 1500,
    looks: int = 8,
) -> NextLooks:
    # leaks simulated step by step from their two rates, not from the curve: on 40 % of
    # the time with a memory of 10 h, a plume seen on 8 looks of 10 while on
    memory, seen_while_on = 10.0, 0.8
    rng = np.random.default_rng(seed)
    rows = []
    for source in range(sources):
        share = shares[source % len(shares)]
        on, before, count, hits = rng.random() < share, None, 0, 0
        for _ in range(looks):
            wait = rng.choice(waits) * rng.uniform(0.5, 1.5)
            # the chance of having switched, from the two rates a and b
            back = (1 - share) if on else share
            if rng.random() < back * -np.expm1(-wait / memory):
                on = not on
            sighted = bool(on and rng.random() < seen_while_on)
            if before:
                rows.append((source, wait, sighted, count, hits))
            count, hits, before = count + 1, hits + sighted, sighted
    names, waits, seen, counts, all_hits = np.array(rows, dtype=float).T
    return NextLooks(names, names, -names, waits, seen, counts, all_hits)


def test_the_chain_finds_the_rates_of_leaks_that_switch():
    looks = _switching_leaks(0)
    found = switching.two_state_markov_chain(looks.seen, looks.hours, STARTS, LIMITS)
    np.testing.assert_allclose(found, [0.8, 0.4, 10.0], rtol=0.15)


def test_a_chain_that_never_misses_starts_at_one():
    looks = _switching_leaks(0)
    found = switching.two_state_markov_chain(
        looks.seen, looks.hours, STARTS, LIMITS, misses=False
    )
    assert found[0] == 1.0
    # the misses are taken for a shorter memory
    assert found[2] < 5.0


@needs_the_knowledge_base
def test_the_runner_on_leaks_that_do_switch():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["leak_seen_again_v1"]
    table = _switching_leaks(1)
    outcomes = plume_sightings.run_seen_again(
        knowledge_base, scenario, {250: table, 500: table}
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    assert found["baseline"].passed
    assert found["baseline"].skill == found["grouped_within_500_m"].skill
    # every leak has the same rates here, so its own record adds nothing
    assert found["against_its_own_record"].passed
    assert found["never_missed"].skill < found["baseline"].skill
    assert found["baseline"].extra["memory_h_min"] > 5.0
    # fitted to the short waits, but asked about every look
    short = found["fitted_within_six_hours"].extra
    assert short["looks"] == found["baseline"].extra["looks"] == table.seen.size
    # and the looks half an hour apart leave out the others
    apart = found["half_an_hour_apart"].extra["looks"]
    assert apart == np.sum(table.hours >= 0.5)


@needs_the_knowledge_base
def test_a_record_of_its_own_wins_where_leaks_differ():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = dict(knowledge_base["leak_seen_again_v1"])
    (against,) = (
        v for v in scenario["variants"] if v["id"] == "against_its_own_record"
    )
    scenario["variants"] = [against]
    # so long apart that the wait says nothing
    table = _switching_leaks(2, shares=(0.1, 0.9), waits=(400.0,))
    (outcome,) = plume_sightings.run_seen_again(knowledge_base, scenario, {250: table})
    assert outcome.skill < -0.02


def test_the_waits_are_told_apart():
    hours, seen = np.array([0.5, 1.0, 3.0, 90.0]), np.array([1.0, 0.0, 1.0, 1.0])
    chances = np.array([0.8, 0.6, 0.5, 0.4])
    found = plume_sightings._by_wait(hours, seen, chances, [1.0, 6.0, 48.0])
    assert [found[f"wait_{g}_looks"] for g in (1, 2, 4)] == [2, 1, 1]
    assert [found[f"wait_{g}_seen"] for g in (1, 2, 4)] == [0.5, 1.0, 1.0]
    assert [found[f"wait_{g}_chance"] for g in (1, 2, 4)] == [0.7, 0.5, 0.4]
    # nothing waited between 6 and 48 h, so there is no share to give
    assert "wait_3_seen" not in found


@needs_the_knowledge_base
def test_a_strategy_selection_leaves_out_is_refused():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = dict(knowledge_base["leak_seen_again_v1"])
    binned = {"id": "a", "expect": "pass", "strategy": "binned_detection_fraction"}
    scenario["variants"] = [binned]
    with pytest.raises(LookupError, match="binned_detection_fraction"):
        plume_sightings.run_seen_again(knowledge_base, scenario, {})
