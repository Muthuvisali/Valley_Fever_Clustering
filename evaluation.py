"""
evaluation.py

Evaluates cluster quality along three dimensions:

  1. Internal validity: silhouette score.
     - For the K-means (primary, numeric ordinal) result: standard
       Euclidean silhouette, appropriate since the data is standardized
       numeric.
     - For the K-Modes (baseline, nominal) result: Gower-distance-based
       silhouette, appropriate for unordered categorical data.

  2. Stability: are clusters an artifact of one particular sample? Fit
     K-means on two overlapping 90% subsamples with different seeds and
     measure agreement (Adjusted Rand Index) on patients common to both.

  3. Qualitative profiling: done in main.py (descriptive, not a "score").
"""

from typing import Tuple
import numpy as np
import pandas as pd
import gower
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42


def euclidean_silhouette(scaled_df: pd.DataFrame, labels: np.ndarray) -> float:
    """Standard silhouette score for the K-means (numeric) result."""
    if len(set(labels)) < 2:
        return float("nan")
    return silhouette_score(scaled_df.to_numpy(), labels)


def gower_silhouette_nominal(nominal_df: pd.DataFrame, labels: np.ndarray) -> float:
    """
    Gower-distance-based silhouette for the K-Modes (nominal) result.
    All columns are cast to object dtype first: the gower library's
    dtype check predates pandas' newer native string dtype and raises a
    TypeError on it otherwise.
    """
    if len(set(labels)) < 2:
        return float("nan")

    safe_df = nominal_df.copy()
    for col in safe_df.columns:
        safe_df[col] = safe_df[col].astype("object")

    distance_matrix = gower.gower_matrix(safe_df)
    return silhouette_score(distance_matrix, labels, metric="precomputed")


def stability_check_kmeans(
    df: pd.DataFrame,
    feature_cols: list,
    k: int,
    subsample_frac: float = 0.9,
    seed_a: int = 1,
    seed_b: int = 2,
) -> Tuple[float, int]:
    """
    Fit K-means on two overlapping random subsamples of the data and
    compute Adjusted Rand Index (ARI) on patients common to both.
    ARI near 1.0 = stable under resampling. ARI near 0.0 = unstable,
    an expected risk given the purely random synthetic data used here.
    """
    rng_a = np.random.default_rng(seed_a)
    rng_b = np.random.default_rng(seed_b)

    n = len(df)
    idx_a = rng_a.choice(n, size=int(n * subsample_frac), replace=False)
    idx_b = rng_b.choice(n, size=int(n * subsample_frac), replace=False)

    sub_a = df.iloc[idx_a].reset_index(drop=True)
    sub_b = df.iloc[idx_b].reset_index(drop=True)

    scaler_a = StandardScaler()
    scaler_b = StandardScaler()
    scaled_a = scaler_a.fit_transform(sub_a[feature_cols])
    scaled_b = scaler_b.fit_transform(sub_b[feature_cols])

    model_a = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    model_b = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)

    labels_a = model_a.fit_predict(scaled_a)
    labels_b = model_b.fit_predict(scaled_b)

    id_to_label_a = dict(zip(sub_a["patient_id"], labels_a))
    id_to_label_b = dict(zip(sub_b["patient_id"], labels_b))

    common_ids = [pid for pid in id_to_label_a if pid in id_to_label_b]
    if len(common_ids) < 10:
        raise ValueError("Not enough overlap between subsamples to compare stability.")

    labels_common_a = [id_to_label_a[pid] for pid in common_ids]
    labels_common_b = [id_to_label_b[pid] for pid in common_ids]

    ari = adjusted_rand_score(labels_common_a, labels_common_b)
    return ari, len(common_ids)


def dbscan_silhouette_excluding_noise(reduced_data: np.ndarray, labels: np.ndarray):
    """
    Silhouette score for DBSCAN results, computed only over non-noise
    points (label != -1), since silhouette is undefined for the noise
    label itself. Returns (score, n_clusters, n_noise, noise_pct).
    Returns (nan, 0, len(labels), 100.0) if fewer than 2 real clusters
    were found.
    """
    n_noise = int(np.sum(labels == -1))
    noise_pct = 100.0 * n_noise / len(labels)
    mask = labels != -1
    n_clusters = len(set(labels[mask])) if mask.sum() > 0 else 0

    if n_clusters < 2:
        return float("nan"), n_clusters, n_noise, noise_pct

    score = silhouette_score(reduced_data[mask], labels[mask])
    return score, n_clusters, n_noise, noise_pct
