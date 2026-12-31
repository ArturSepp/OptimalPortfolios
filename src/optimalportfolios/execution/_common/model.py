"""Classify model support with is_model_zero at 1e-6 of NAV (0.01 bp).

The mask leaves raw target weights unchanged. Actual holdings and ticket counts use
a separate tolerance in the execution domain.
"""
import numpy as np
import pandas as pd

MODEL_WEIGHT_ZERO_TOLERANCE = 1e-6


def is_model_zero(weights: pd.Series) -> pd.Series:
    """Classify model residuals without modifying the raw objective weights."""
    return np.abs(weights) <= MODEL_WEIGHT_ZERO_TOLERANCE
