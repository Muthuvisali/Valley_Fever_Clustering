"""
preprocessing.py

Prepares the synthetic patient DataFrame for two clustering approaches:

  1. K-means on standardized numeric-encoded data (PRIMARY METHOD).
     All 20 variables (10 binary symptoms, 10 ordinal 0/1/2 SDoH risk
     scores) are treated as numbers, because their ordering is real and
     meaningful (a risk score of 2 genuinely represents "more" than 1).
     Standardization ensures no single variable dominates distance
     calculations just because of its scale.

  2. K-Modes on the same values treated as unordered nominal categories
     (COMPARISON BASELINE). This deliberately discards the ordinal
     structure, so comparing its results against K-means demonstrates,
     empirically, what is lost by ignoring order rather than just
     asserting it matters.
"""

from typing import List
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_generator import SYMPTOM_COLS, SDOH_COLS

ALL_FEATURE_COLS: List[str] = SYMPTOM_COLS + SDOH_COLS


def prepare_for_kmeans_primary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize all 20 feature columns as numeric for K-means.
    patient_id is dropped since it carries no clustering signal.
    """
    feature_df = df[ALL_FEATURE_COLS].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_df)
    return pd.DataFrame(scaled, columns=ALL_FEATURE_COLS, index=feature_df.index)


def prepare_for_kmodes_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast all 20 feature columns to string/object dtype so K-Modes treats
    them as unordered nominal categories, deliberately discarding the
    real ordinal structure for comparison purposes.
    """
    feature_df = df[ALL_FEATURE_COLS].copy()
    for col in ALL_FEATURE_COLS:
        feature_df[col] = feature_df[col].astype(str)
    return feature_df
