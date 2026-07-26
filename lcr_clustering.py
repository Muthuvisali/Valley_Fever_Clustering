"""
lcr_clustering.py

Latent Class Regression (LCR): LCA's measurement model (the same 20
symptom/SDoH variables) fit JOINTLY with a structural model where an
external covariate predicts class membership via multinomial logistic
regression. Implemented with stepmix's structural="covariate" model.

Run here on synthetic data using occupation_type as the covariate,
since it's the one variable we have that is genuinely, causally
upstream of everything else in this dataset (see data_generator.py),
letting us formally test whether discovered classes recover it, not
just check descriptive alignment.

IMPORTANT LESSON BUILT INTO THIS MODULE: occupation_type is NOMINAL
(outdoor_exposure / indoor_service / unemployed / disabled), not
ordinal. An earlier version of this analysis integer-encoded it as a
single linear covariate (0,1,2,3) and found the structural coefficient
was NOT statistically significant (bootstrap p around 0.08-0.09), even
though the relationship is real and was deliberately built into the
data. Dummy-coding the covariate properly (one-hot, drop first
category as reference) resolved this: two of three categories came
back highly significant (p < 0.0001). This is the same nominal-vs-
ordinal mistake caught earlier with K-Prototypes, resurfacing in a new
place, and this module implements the corrected version by default.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd
from scipy.stats import norm
from stepmix import StepMix

from data_generator import SYMPTOM_COLS, SDOH_COLS

ALL_FEATURE_COLS = SYMPTOM_COLS + SDOH_COLS
RANDOM_SEED = 42


def _noise_diagnostic(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Same check used in every other method: flag any symptom column
    achieving near-perfect purity against the class assignment."""
    flags = {}
    for symptom in SYMPTOM_COLS:
        ct = pd.crosstab(df[symptom], labels)
        purity = (ct / ct.sum(axis=0)).max().max()
        if purity > 0.95:
            flags[symptom] = round(float(purity), 3)
    return flags


def run(
    df: pd.DataFrame,
    covariate_col: str = "occupation_type",
    class_range: range = range(2, 6),
    n_bootstrap: int = 200,
) -> dict:
    """
    Fit LCR: measurement model on ALL_FEATURE_COLS, structural model
    (multinomial logistic regression) on `covariate_col`, dummy-coded
    since it is nominal. Selects number of classes by BIC, runs the
    noise diagnostic, and computes bootstrap significance (z-scores,
    p-values) for every structural coefficient, so significance is
    tested formally rather than assumed from a descriptive pattern.

    Parameters
    ----------
    df : DataFrame including patient_id, the 20 feature columns, and
         the covariate column (e.g. occupation_type).
    covariate_col : name of the NOMINAL covariate column to dummy-code
         and use as the structural predictor of class membership.
    class_range : range of class counts to try; best chosen by BIC.
    n_bootstrap : number of bootstrap resamples for significance testing.
    """
    X = df[ALL_FEATURE_COLS].to_numpy()

    # Dummy-code the nominal covariate (drop_first=True sets the first
    # category alphabetically as the reference level). Never integer-
    # encode a nominal variable and feed it as a single linear
    # covariate, that is the mistake this module exists to avoid.
    dummies = pd.get_dummies(df[covariate_col], prefix=covariate_col.replace("_type", ""), drop_first=True)
    covariate_names = list(dummies.columns)
    Y = dummies.astype(float).to_numpy()

    bic_by_n = {}
    labels_by_n = {}
    models_by_n = {}
    for n_classes in class_range:
        model = StepMix(
            n_components=n_classes, measurement="categorical", structural="covariate",
            random_state=RANDOM_SEED, n_init=10, verbose=0,
        )
        model.fit(X, Y)
        labels_by_n[n_classes] = model.predict(X, Y)
        bic_by_n[n_classes] = model.bic(X, Y)
        models_by_n[n_classes] = model

    chosen_n = min(bic_by_n, key=bic_by_n.get)
    final_labels = labels_by_n[chosen_n]
    final_model = models_by_n[chosen_n]
    noise_flags = _noise_diagnostic(df, final_labels)

    # Formal significance testing via bootstrap, not just descriptive alignment
    stats = final_model.bootstrap_stats(X, Y, n_repetitions=n_bootstrap, progress_bar=False)
    beta_mean = stats["sm_mean"].loc[("covariate", "beta")]
    beta_std = stats["sm_std"].loc[("covariate", "beta")]

    significance_table = []
    feature_to_name = {f"feature_{i}": name for i, name in enumerate(covariate_names)}
    for cls in beta_mean.columns:
        for covariate_row in beta_mean.index:
            b = beta_mean.loc[covariate_row, cls]
            s = beta_std.loc[covariate_row, cls]
            z = b / s if s > 0 else float("nan")
            p = 2 * (1 - norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
            readable_name = feature_to_name.get(covariate_row, covariate_row)
            significance_table.append({
                "class": int(cls), "covariate": readable_name,
                "beta": round(float(b), 4), "bootstrap_se": round(float(s), 4),
                "z": round(float(z), 3), "p_value": round(float(p), 4),
            })

    df_out = df.copy()
    df_out["lcr_class"] = final_labels
    profile = df_out.groupby("lcr_class")[ALL_FEATURE_COLS].mean().round(2)

    return {
        "covariate_col": covariate_col,
        "covariate_dummy_names": covariate_names,
        "chosen_n_classes": int(chosen_n),
        "bic_by_n": {str(k): float(v) for k, v in bic_by_n.items()},
        "noise_diagnostic": noise_flags if noise_flags else "none detected",
        "significance_table": significance_table,
        "labels": final_labels,
        "profile": profile,
        "df_with_clusters": df_out,
    }
