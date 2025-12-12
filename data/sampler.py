"""
Sampling utilities for DDI datasets.

Currently unused in the main pipeline but kept for future experiments
or quick subsampling of the DDI interactions.
"""
import pandas as pd


def sample_ddi(ddi_df: pd.DataFrame, n_interactions: int = 1000) -> pd.DataFrame:
    """Sample a subset of DDI interactions."""
    if len(ddi_df) <= n_interactions:
        return ddi_df.copy()
    return ddi_df.sample(n=n_interactions, random_state=42).reset_index(drop=True)
