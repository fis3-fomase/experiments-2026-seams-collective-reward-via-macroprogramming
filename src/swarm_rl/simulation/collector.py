"""A DataCollector whose dataframe is safe to read while a step is in flight."""

from __future__ import annotations

import pandas as pd
from mesa import DataCollector


class StepSafeDataCollector(DataCollector):
    """``DataCollector`` that tolerates being read from another thread.

    ``collect()`` appends to each reporter's list one at a time. The live Solara dashboard renders
    from a different thread than the one stepping the model, so a render can land midway through a
    collect -- some columns already extended, others not. pandas then refuses to build the frame::

        ValueError: Length of values (393) does not match length of index (392)

    Trimming every column to the shortest one makes any read self-consistent. The in-flight row
    simply shows up on the next render. Once a run has finished, every column is the same length
    and the trim is a no-op, so the CSV written by ``scripts/run.py`` is unaffected.
    """

    def get_model_vars_dataframe(self) -> pd.DataFrame:
        columns = self.model_vars
        if not columns:
            return pd.DataFrame()
        # Snapshot the lists first: they can still grow while we are building the frame.
        snapshot = {name: list(values) for name, values in columns.items()}
        length = min((len(values) for values in snapshot.values()), default=0)
        return pd.DataFrame({name: values[:length] for name, values in snapshot.items()})
