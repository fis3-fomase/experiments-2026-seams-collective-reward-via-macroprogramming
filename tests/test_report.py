"""The report's arithmetic: confidence intervals over seeds."""

from __future__ import annotations

import pandas as pd
import pytest

from swarm_rl.viz.report import with_ci


def test_confidence_interval_is_over_seeds_and_collapses_for_one():
    frame = pd.DataFrame({"cell": ["a"] * 5 + ["b"], "value": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]})
    stats = with_ci(frame, ["cell"], "value").set_index("cell")
    assert stats.loc["a", "mean"] == pytest.approx(0.3)
    assert stats.loc["a", "lo"] < 0.3 < stats.loc["a", "hi"]
    # A single seed has no interval to report; widening it to infinity would be worse than nothing.
    assert stats.loc["b", "lo"] == stats.loc["b", "hi"] == pytest.approx(0.9)
