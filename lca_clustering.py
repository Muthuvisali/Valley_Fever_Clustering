"""
lca_clustering.py

Latent Class Analysis (LCA), tested as the literature-established gold
standard for SDoH patient phenotyping. Unlike K-means, LCA is a
probabilistic mixture model built natively for categorical/ordinal
indicators: it models the probability of each response pattern
directly, rather than forcing values through a Euclidean-distance lens.

This is the method the real published SDoH phenotyping literature
converges on (e.g. studies applying LCA to PRAPARE-collected EHR SDoH
data), specifically because it handles collinearity among SDoH factors
without requiring an a priori assumption about which variables are
"signal" versus "noise", which is exactly the assumption our PCA fix
depended on and which does not safely transfer to real data.

Implemented with the `stepmix` package (real, peer-reviewed-adjacent,
actively maintained Python LCA/mixture-model library), using a
categorical (multinoulli) measurement model, appropriate for both the
binary symptom columns and the 3-level ordinal SDoH columns.
"""

from typing import Dict
import numpy as np
import pandas as pd
from stepmix import StepMix

RANDOM_SEED = 42


def run_lca_for_class_range(df: pd.DataFrame, feature_cols: list, class_range: range) -> Dict[int, dict]:
    """
    Fit LCA models across a range of class counts. Returns, per class
    count: the fitted model, hard class assignments (modal assignment),
    and BIC (lower is better; this is LCA's principled analogue to
    K-means' elbow method, but grounded in a real statistical criterion
    rather than a curvature heuristic).
    """
    X = df[feature_cols].to_numpy()
    results = {}
    for n_classes in class_range:
        model = StepMix(
            n_components=n_classes,
            measurement="categorical",
            random_state=RANDOM_SEED,
            n_init=10,
            verbose=0,
        )
        model.fit(X)
        labels = model.predict(X)
        bic = model.bic(X)
        results[n_classes] = {"model": model, "labels": labels, "bic": bic}
    return results


def select_classes_by_bic(bic_by_n: Dict[int, float]) -> int:
    """Select the class count with the lowest BIC (standard LCA convention)."""
    return min(bic_by_n, key=bic_by_n.get)


def class_response_profile(df: pd.DataFrame, labels: np.ndarray, feature_cols: list) -> pd.DataFrame:
    """
    Mean value of each raw feature per latent class, for the same
    clinical-interpretability purpose as the K-means cluster profile
    table: describing what each class looks like in plain terms.
    """
    temp = df.copy()
    temp["lca_class"] = labels
    return temp.groupby("lca_class")[feature_cols].mean().round(2)
