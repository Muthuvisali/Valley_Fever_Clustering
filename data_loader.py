"""
data_loader.py

Loads and validates patient data from ANY source (synthetic or real),
so the exact same clustering pipeline that runs on synthetic data can
run unmodified on a real dataset, as long as it roughly matches the
expected schema. Real EHR extracts will have problems synthetic data
never does: missing values, out-of-range entries from extraction
errors, unexpected column names. This module's job is to catch and
handle those problems explicitly, with a clear report of what happened,
rather than silently producing garbage or crashing on the first NaN.
"""

from typing import Tuple, Dict
import numpy as np
import pandas as pd

from data_generator import SYMPTOM_COLS, SDOH_COLS

ALL_FEATURE_COLS = SYMPTOM_COLS + SDOH_COLS
REQUIRED_COLS = ["patient_id"] + ALL_FEATURE_COLS

SYMPTOM_VALID_VALUES = {0, 1}
SDOH_VALID_VALUES = {0, 1, 2}

MAX_MISSING_FRACTION_PER_ROW = 0.3  # exclude a patient if >30% of their 20 features are missing


def load_patient_data(source, verbose: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """
    Load and validate patient data for the clustering pipeline.

    Parameters
    ----------
    source : str or pd.DataFrame
        Either a path to a CSV file, or an already-loaded DataFrame
        (e.g. a real EHR extract).
    verbose : bool
        Print a validation report.

    Returns
    -------
    (clean_df, report) : the validated, imputed DataFrame ready for
    preprocessing.py, and a dict summarizing every issue found and how
    it was handled. The report is meant to be saved alongside outputs
    so any real run is auditable, not a black box.
    """
    df = pd.read_csv(source) if isinstance(source, str) else source.copy()
    report = {"n_input_rows": len(df), "issues": []}

    # 1. Schema check: are the expected columns present at all?
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input data is missing required columns: {missing_cols}. "
            f"Expected schema: {REQUIRED_COLS}. "
            f"If this is real EHR data with different column names, rename "
            f"them to match this schema before loading, since the clustering "
            f"pipeline is written against these exact 20 feature names."
        )

    df = df[REQUIRED_COLS].copy()

    # 2. Range validation: flag values outside the documented valid range
    #    per column type, rather than silently accepting extraction errors.
    for col in SYMPTOM_COLS:
        bad_mask = ~df[col].isin(SYMPTOM_VALID_VALUES) & df[col].notna()
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            report["issues"].append(
                f"{col}: {n_bad} rows had a value outside {SYMPTOM_VALID_VALUES} "
                f"(binary expected). These were set to missing and imputed below."
            )
            df.loc[bad_mask, col] = np.nan

    for col in SDOH_COLS:
        bad_mask = ~df[col].isin(SDOH_VALID_VALUES) & df[col].notna()
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            report["issues"].append(
                f"{col}: {n_bad} rows had a value outside {SDOH_VALID_VALUES} "
                f"(0/1/2 ordinal expected). These were set to missing and imputed below."
            )
            df.loc[bad_mask, col] = np.nan

    # 3. Missing data handling: exclude patients with too much missing data
    #    outright, rather than imputing a patient who is mostly unknown.
    missing_frac = df[ALL_FEATURE_COLS].isna().mean(axis=1)
    exclude_mask = missing_frac > MAX_MISSING_FRACTION_PER_ROW
    n_excluded = int(exclude_mask.sum())
    if n_excluded > 0:
        report["issues"].append(
            f"{n_excluded} patients excluded entirely: more than "
            f"{MAX_MISSING_FRACTION_PER_ROW*100:.0f}% of their 20 feature values "
            f"were missing or invalid, too sparse to impute responsibly."
        )
    df = df[~exclude_mask].reset_index(drop=True)

    # 4. Impute remaining, modest missingness using per-column MODE, not mean.
    #    Mean imputation is inappropriate here: these are ordinal/binary risk
    #    levels, not continuous measurements, and a mean like 1.34 is not a
    #    real, interpretable category. Mode preserves a value that actually
    #    occurs in the data.
    imputed_counts = {}
    for col in ALL_FEATURE_COLS:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if len(mode_val) > 0 else 0
            df[col] = df[col].fillna(fill_val)
            imputed_counts[col] = {"n_imputed": n_missing, "fill_value": int(fill_val)}
    if imputed_counts:
        report["issues"].append(f"Imputed remaining missing values per-column using mode: {imputed_counts}")

    # 5. Final type enforcement, since imputation/CSV round-tripping can
    #    silently turn integer columns into floats.
    for col in ALL_FEATURE_COLS:
        df[col] = df[col].astype(int)

    report["n_output_rows"] = len(df)
    report["n_excluded"] = n_excluded

    if verbose:
        print(f"[data_loader] Loaded {report['n_input_rows']} input rows -> "
              f"{report['n_output_rows']} clean rows ({n_excluded} excluded).")
        for issue in report["issues"]:
            print(f"[data_loader]   - {issue}")
        if not report["issues"]:
            print("[data_loader]   - No missing values or out-of-range entries found.")

    return df, report
