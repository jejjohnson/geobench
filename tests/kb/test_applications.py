"""Applications share words through the general layer, and reuse can be counted."""

from __future__ import annotations

import pytest

from geobench.kb.runners import mapping as mapping_runner


@pytest.mark.slow
def test_every_variant_of_the_column_map_behaves_as_expected(knowledge_base):
    scenario = knowledge_base["basin_xch4_field_v1"]
    for outcome in mapping_runner.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
