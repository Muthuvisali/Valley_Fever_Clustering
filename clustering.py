"""
clustering.py

PRIMARY METHOD: K-means on standardized numeric-encoded data. Chosen
because every variable in the real schema (10 binary symptoms, 10
ordinal 0/1/2 SDoH risk scores) has a genuine order, and K-means'
Euclidean distance correctly respects that order (distance from 0 to 2
is properly larger than 0 to 1).

COMPARISON BASELINE: K-Modes (Huang, 1997), via the kmodes library.
Treats the same 20 variables as unordered nominal categories, discarding
the real ordinal structure. Comparing its output against K-means
demonstrates empirically what is lost by ignoring order, rather than
just asserting it matters.
"""

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from kmodes.kmodes import KModes

RANDOM_SEED = 42


def run_kmeans_for_k_range(scaled_df: pd.DataFrame, k_range: range = range(2, 8)) -> Dict[int, dict]:
    """
    Fit K-means for each k in k_range on standardized numeric data.
    Returns labels and inertia (used for elbow selection) per k.
    """
    results = {}
    matrix = scaled_df.to_numpy()

    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        labels = model.fit_predict(matrix)
        results[k] = {"model": model, "labels": labels, "inertia": model.inertia_}
    return results


def run_kmodes_for_k_range(nominal_df: pd.DataFrame, k_range: range = range(2, 8)) -> Dict[int, dict]:
    """
    Fit K-Modes for each k in k_range, treating all columns as nominal
    categories (order discarded intentionally, for comparison).
    """
    results = {}
    matrix = nominal_df.to_numpy()

    for k in k_range:
        model = KModes(n_clusters=k, init="Cao", n_init=5, random_state=RANDOM_SEED, verbose=0)
        labels = model.fit_predict(matrix)
        results[k] = {"model": model, "labels": labels, "cost": model.cost_}
    return results


def select_k_by_elbow(costs: Dict[int, float]) -> int:
    """
    Elbow heuristic: pick k where the second derivative (curvature) of
    the cost curve is largest, i.e. where the bend is sharpest. Falls
    back to the first k if the range is too short to compute curvature.
    """
    ks = sorted(costs.keys())
    values = [costs[k] for k in ks]

    if len(ks) < 3:
        return ks[0]

    diffs2 = []
    for i in range(1, len(values) - 1):
        d2 = values[i - 1] - 2 * values[i] + values[i + 1]
        diffs2.append((ks[i], d2))

    return max(diffs2, key=lambda x: x[1])[0]
