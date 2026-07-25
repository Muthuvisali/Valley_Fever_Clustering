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


# ============================================================
# PCA + K-means (the justified fix for the noise-chasing problem
# found when clustering directly on all 20 standardized dimensions)
# ============================================================

from sklearn.decomposition import PCA


def run_pca_kmeans(scaled_df: pd.DataFrame, n_components: int, k: int):
    """
    Reduce standardized data to n_components via PCA, then fit K-means
    on the reduced space. Returns (pca_model, reduced_array, kmeans_model,
    labels). Chosen n_components=2 in main.py because top-2 components
    were empirically shown to concentrate the real correlated SDoH signal
    while independent noise symptoms spread thin across later,
    lower-variance components (see PCA loadings analysis).
    """
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    reduced = pca.fit_transform(scaled_df.to_numpy())
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    labels = model.fit_predict(reduced)
    return pca, reduced, model, labels


# ============================================================
# DBSCAN (density-based alternative, tested for its outlier-flagging
# property; empirically did not outperform K-means on this data,
# see evaluation writeup)
# ============================================================

from sklearn.cluster import DBSCAN


def run_dbscan_for_eps_range(reduced_data: np.ndarray, eps_range: list, min_samples: int = 5) -> dict:
    """
    Fit DBSCAN across a list of eps values (no single "elbow" method
    exists for DBSCAN's eps the way it does for K-means' k; eps values
    here were chosen from the k-distance graph, standard DBSCAN
    practice). Returns labels, cluster count, and noise count per eps.
    """
    results = {}
    for eps in eps_range:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(reduced_data)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        results[eps] = {"labels": labels, "n_clusters": n_clusters, "n_noise": n_noise}
    return results
