"""Regenerating a figure from the same data must give the same file, byte for byte."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from swarm_rl.viz.style import save

SECONDS_PER_DAY = 86_400


def render(path: Path) -> Path:
    figure, axis = plt.subplots()
    axis.plot([0, 1, 2], [2, 0, 1])
    return save(figure, path)


def test_saved_figures_do_not_embed_the_time_they_were_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Matplotlib reads the build clock from here, so this simulates rendering on another day.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    first = render(tmp_path / "first" / "figure.png")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(SECONDS_PER_DAY))
    second = render(tmp_path / "second" / "figure.png")

    for suffix in (".pdf", ".png"):
        assert first.with_suffix(suffix).read_bytes() == second.with_suffix(suffix).read_bytes()
