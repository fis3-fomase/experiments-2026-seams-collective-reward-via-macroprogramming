"""A DataCollector whose dataframe is safe to read while a step is in flight."""

from __future__ import annotations

import pandas as pd
from mesa import DataCollector


class StepSafeDataCollector(DataCollector):
    """``DataCollector`` that tolerates being read from another thread.
    """

    def get_model_vars_dataframe(self) -> pd.DataFrame:
        columns = self.model_vars
        if not columns:
            return pd.DataFrame()
        # Snapshot the lists first: they can still grow while we are building the frame.
        snapshot = {name: list(values) for name, values in columns.items()}
        length = min((len(values) for values in snapshot.values()), default=0)
        return pd.DataFrame({name: values[:length] for name, values in snapshot.items()})
