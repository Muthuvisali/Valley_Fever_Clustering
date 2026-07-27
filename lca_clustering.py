"""
lca_clustering.py

Method intended for real EHR data: Latent Class Analysis (LCA).

Run here on synthetic data only because real data is not yet available;
this is the method that should be pointed at real EHR data once it
exists (see data_loader.py --input support in main.py), not the
PCA+K-means path, which is only validated by knowing the synthetic
symptoms are pure noise by construction, a guarantee real data won't
give us.

Chosen because the published literature on clustering real,
EHR-collected SDoH data (e.g. using the PRAPARE screening instrument)
converges on LCA specifically for this task, since SDoH factors have
documented collinearity and LCA models categorical response patterns
natively, without requiring a variance-based reduction step to avoid
noise domination. Number of classes is selected via BIC, a formal
statistical criterion, rather than a visual heuristic. Note: the class
range swept here starts at 2, not 1 (see README "How I Validated My
Clusters" for the gap that leaves in this selection).
"""

from typing import Dict
import numpy as np
import pandas as pd
from stepmix import StepMix

from data_generator import SYMPTOM_COLS, SDOH_COLS

ALL_FEATURE_COLS = SYMPTOM_COLS + SDOH_COLS
RANDOM_SEED = 42


def _noise_diagnostic(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Same check used in the PCA+K-means path: flag any symptom column
    achieving near-perfect purity against the class assignment."""
    flags = {}
    for symptom in SYMPTOM_COLS:
        ct = pd.crosstab(df[symptom], labels)
        purity = (ct / ct.sum(axis=0)).max().max()
        if purity > 0.95:
            flags[symptom] = round(float(purity), 3)
    return flags


def run(df: pd.DataFrame, class_range: range = range(2, 7)) -> dict:
    """
    Fit LCA across a range of class counts, select the best by BIC
    (lower is better), and profile the resulting classes using raw
    variable means for clinical readability.
    """
    X = df[ALL_FEATURE_COLS].to_numpy()

    bic_by_n = {}
    labels_by_n = {}
    for n_classes in class_range:
        model = StepMix(
            n_components=n_classes, measurement="categorical",
            random_state=RANDOM_SEED, n_init=10, verbose=0,
        )
        model.fit(X)
        labels_by_n[n_classes] = model.predict(X)
        bic_by_n[n_classes] = model.bic(X)

    chosen_n = min(bic_by_n, key=bic_by_n.get)
    final_labels = labels_by_n[chosen_n]
    noise_flags = _noise_diagnostic(df, final_labels)

    df_out = df.copy()
    df_out["lca_class"] = final_labels
    profile = df_out.groupby("lca_class")[ALL_FEATURE_COLS].mean().round(2)

    return {
        "chosen_n_classes": int(chosen_n),
        "bic_by_n": {str(k): float(v) for k, v in bic_by_n.items()},
        "noise_diagnostic": noise_flags if noise_flags else "none detected",
        "labels": final_labels,
        "profile": profile,
        "df_with_clusters": df_out,
    }
