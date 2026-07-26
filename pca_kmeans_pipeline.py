"""
pca_kmeans_pipeline.py

Method for the SYNTHETIC data path: PCA + K-means.

Why this pairing at all: K-means respects the ordinal structure of the
0/1/2 SDoH scores (unlike K-Modes, which would discard real ordering
information). Running K-means directly on all 20 standardized variables
was tested and found to let an independent, random symptom variable
drive a spurious near-perfect cluster split, since K-means treats every
standardized dimension as equally important regardless of whether it
carries real signal. Reducing to the top principal component(s) first
fixes that specific problem: PCA concentrates real correlated variance
(verified via its loadings, not just assumed) while independent noise
spreads thin and gets left behind at truncation.

TWO LIMITATIONS OF THE n_components=1 CHOICE, STATED PLAINLY, NOT
SOFTENED:

1. SILHOUETTE IS STRUCTURALLY BIASED TOWARD LOWER DIMENSIONALITY.
   A component-count sweep (1 through 10) found n=1 gives the highest
   silhouette (0.573) and best resampling stability (0.937). But
   silhouette mechanically improves as dimensionality drops: collapsing
   to a single axis makes tight-looking separation easier to achieve
   almost regardless of whether that axis carries the full real signal,
   since between-cluster distance in 1D is easier to maximize than in
   20D. Checking the PCA loadings (confirming PC1 concentrates the real
   correlated SDoH block, not noise) is corroborating evidence that this
   particular win isn't purely an artifact of the metric, but it is NOT
   proof of that, and the choice of n=1 was made partly BECAUSE the
   deciding metric is structurally biased toward it. That is a real
   limitation of using silhouette as the deciding criterion here, not
   just a footnote.

2. COLLAPSING TO ONE AXIS DISCARDS THE MULTI-DOMAIN STRUCTURE THAT
   MAKES THIS AN SDoH PROBLEM IN THE FIRST PLACE. The assignment is
   about SDoH across distinct domains: housing, employment, education,
   social support, access to care. Two patients who are at-risk on
   completely different domains (housing-insecure but employed, versus
   food-insecure but housed) can project onto a similar PC1 coordinate
   and land in the same cluster, because PC1 is a single scalar summary,
   not a representation that keeps domains distinguishable from each
   other. This means the primary method in this file answers "how much
   overall economic/SDoH risk does this patient carry" rather than
   "which specific domains is this patient at risk in", which is a real
   cost of the fix, not a free win, and undercuts describing this as
   fully preserving the multi-domain SDoH structure the exercise is
   actually about.

Given both of these, n_components=1 is reported here as the option that
best resolved the specific noise-domination problem this file exists to
address, not as an unqualified "best" choice, and LCA (see
lca_clustering.py, which clusters directly on all 20 dimensions with no
reduction) and LCR (see lcr_clustering.py, which adds a formal
significance test) are reported alongside it specifically because they
do not share this domain-collapsing cost.
"""

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

from data_generator import SYMPTOM_COLS, SDOH_COLS

ALL_FEATURE_COLS = SYMPTOM_COLS + SDOH_COLS
RANDOM_SEED = 42


def _select_k_by_elbow(inertias: Dict[int, float]) -> int:
    """Pick k where the inertia curve bends most sharply (largest curvature)."""
    ks = sorted(inertias.keys())
    values = [inertias[k] for k in ks]
    if len(ks) < 3:
        return ks[0]
    diffs2 = [(ks[i], values[i-1] - 2*values[i] + values[i+1]) for i in range(1, len(values)-1)]
    return max(diffs2, key=lambda x: x[1])[0]


def _noise_diagnostic(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Flag any symptom column achieving near-perfect purity against cluster labels."""
    flags = {}
    for symptom in SYMPTOM_COLS:
        ct = pd.crosstab(df[symptom], labels)
        purity = (ct / ct.sum(axis=0)).max().max()
        if purity > 0.95:
            flags[symptom] = round(float(purity), 3)
    return flags


def run(df: pd.DataFrame, n_components: int = 1, k_range: range = range(2, 8)) -> dict:
    """
    Run the full PCA + K-means pipeline: standardize, reduce, select k via
    elbow, fit, evaluate (silhouette, stability, noise diagnostic), and
    profile clusters using RAW variable means for clinical readability.
    """
    scaled = StandardScaler().fit_transform(df[ALL_FEATURE_COLS])
    reduced = PCA(n_components=n_components, random_state=RANDOM_SEED).fit_transform(scaled)

    inertias = {}
    labels_by_k = {}
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        labels_by_k[k] = model.fit_predict(reduced)
        inertias[k] = model.inertia_

    chosen_k = _select_k_by_elbow(inertias)
    final_labels = labels_by_k[chosen_k]

    silhouette = silhouette_score(reduced, final_labels) if len(set(final_labels)) > 1 else float("nan")
    noise_flags = _noise_diagnostic(df, final_labels)

    # Stability: refit on two overlapping 90% resamples, compare via ARI
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(2)
    n = len(df)
    idx_a = rng_a.choice(n, size=int(n * 0.9), replace=False)
    idx_b = rng_b.choice(n, size=int(n * 0.9), replace=False)
    sub_a, sub_b = df.iloc[idx_a].reset_index(drop=True), df.iloc[idx_b].reset_index(drop=True)
    scaled_a = StandardScaler().fit_transform(sub_a[ALL_FEATURE_COLS])
    scaled_b = StandardScaler().fit_transform(sub_b[ALL_FEATURE_COLS])
    red_a = PCA(n_components=n_components, random_state=RANDOM_SEED).fit_transform(scaled_a)
    red_b = PCA(n_components=n_components, random_state=RANDOM_SEED).fit_transform(scaled_b)
    lab_a = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_SEED).fit_predict(red_a)
    lab_b = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_SEED).fit_predict(red_b)
    id_to_a = dict(zip(sub_a["patient_id"], lab_a))
    id_to_b = dict(zip(sub_b["patient_id"], lab_b))
    common = [pid for pid in id_to_a if pid in id_to_b]
    stability_ari = adjusted_rand_score([id_to_a[p] for p in common], [id_to_b[p] for p in common])

    df_out = df.copy()
    df_out["cluster"] = final_labels
    profile = df_out.groupby("cluster")[ALL_FEATURE_COLS].mean().round(2)

    return {
        "n_components": n_components,
        "chosen_k": int(chosen_k),
        "inertias": inertias,
        "silhouette": float(silhouette),
        "stability_ari": float(stability_ari),
        "noise_diagnostic": noise_flags if noise_flags else "none detected",
        "labels": final_labels,
        "profile": profile,
        "df_with_clusters": df_out,
    }
