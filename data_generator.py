"""
data_generator.py

Generates a synthetic Valley Fever patient dataset using the real schema
from this research group's own work (A. Zoha, M. Potla, G. Leroy,
F. Donovan, et al., "Overcoming Annotation and Privacy Bottlenecks:
LLM-Labeled Synthetic Data for Augmenting Valley Fever Symptom
Extraction", AI Health Innovation Symposium, University of Arizona,
Feb 25, 2026):

  - 10 symptoms, binary presence/absence
  - 10 SDoH categories, each on the lab's own 3-level ordinal scheme:
    0 = not mentioned, 1 = mentioned without risk, 2 = risk-indicating
    mention

DESIGN, VERSION 2 (locked assumptions):

Unlike version 1 (fully independent random draws for every column), this
version builds in a documented, defensible correlation structure for the
SDoH variables only, grounded in verified sources:

  - occupation_type is a single latent "root" variable per patient
    (outdoor_exposure / indoor_service / unemployed / disabled), not
    itself one of the 20 modeled feature columns, included in the output
    only for transparency/auditability.

  - BRANCH 1 (economic pathway): occupation_type drives `income`, which
    in turn drives `housing`, `food`, `transportation`, `education`, and
    `healthcare_access`. This reflects the CDC Healthy People 2030
    framework, which groups income, employment, and poverty together
    under a single "Economic Stability" domain because they are treated
    as interdependent, not independent.

  - BRANCH 2 (exposure pathway): occupation_type ALSO, and INDEPENDENTLY
    of income, drives `environment`. This reflects OSHA and CDPH
    guidance stating that outdoor, soil-disturbing occupations
    (construction, agriculture, etc.) carry elevated Valley Fever
    exposure risk regardless of income level, since infection occurs
    from inhaling fungal spores released when soil is disturbed. A
    construction worker and an indoor service worker can share the same
    income tier while differing sharply on this branch.

  - `social_support` and `neighborhood` remain purely independent random,
    since no specific documented mechanism connects them to occupation
    the way income and environment have been shown to.

  - ALL 10 SYMPTOM COLUMNS REMAIN FULLY INDEPENDENT of every SDoH
    variable (locked "Option A"). This is a deliberate choice: linking
    environment exposure risk to respiratory symptom likelihood would be
    clinically plausible, but the specific correlation strength would be
    invented, not sourced. This is named explicitly as a real-world
    extension in the README, not silently omitted.

  - IMPORTANT, STATED PLAINLY: the citations above (CDC, OSHA, CDPH)
    support the QUALITATIVE DIRECTION of a relationship (outdoor work
    correlates with exposure risk; low income cascades toward housing/
    food/transport risk). They say NOTHING about the specific numeric
    probabilities used below (e.g. why INCOME_PROBS_BY_OCCUPATION is
    [0.45, 0.35, 0.20] and not some other triple). Those exact numbers
    are invented, in the same sense that the "purely random" columns
    are invented, the difference is qualitative direction is
    literature-grounded here and isn't for the random columns, not that
    these numbers themselves carry any more empirical support. Framing
    this data as "citation-grounded" without this distinction would
    overstate the actual rigor of the simulation.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42

SYMPTOM_COLS = [
    "fever", "fatigue", "night_sweats", "weight_loss", "cough",
    "shortness_of_breath", "chest_pain", "headache", "rash", "body_aches",
]

SDOH_COLS = [
    "housing", "occupation", "transportation", "income", "social_support",
    "environment", "education", "food", "healthcare_access", "neighborhood",
]

# The latent root variable. Not a modeled feature column; included in
# output for transparency only, and dropped before clustering by
# preprocessing.py (which only selects SYMPTOM_COLS + SDOH_COLS).
OCCUPATION_TYPES = ["outdoor_exposure", "indoor_service", "unemployed", "disabled"]
OCCUPATION_TYPE_PROBS = [0.25, 0.35, 0.25, 0.15]

# --- BRANCH 1: economic pathway --------------------------------------
# P(income risk level | occupation_type). Deliberately near-identical
# for outdoor_exposure and indoor_service, encoding that employment type
# alone should not distinguish income tier (a construction worker and a
# customer service rep can earn similarly); unemployed/disabled carry
# meaningfully higher income-risk probability.
INCOME_PROBS_BY_OCCUPATION = {
    "outdoor_exposure": [0.45, 0.35, 0.20],
    "indoor_service":   [0.45, 0.35, 0.20],
    "unemployed":       [0.10, 0.30, 0.60],
    "disabled":         [0.10, 0.25, 0.65],
}

# P(downstream SDoH risk level | income risk level). Applied
# independently to housing, food, transportation, education, and
# healthcare_access: each is drawn separately from this same conditional
# distribution given a patient's income level, not copied identically.
DOWNSTREAM_PROBS_BY_INCOME = {
    0: [0.55, 0.30, 0.15],  # low income risk -> mostly low downstream risk
    1: [0.35, 0.35, 0.30],
    2: [0.15, 0.30, 0.55],  # high income risk -> mostly high downstream risk
}
DOWNSTREAM_COLS_FROM_INCOME = ["housing", "food", "transportation", "education", "healthcare_access"]

# --- BRANCH 2: exposure pathway (independent of income) --------------
# P(environment risk level | occupation_type). Outdoor/soil-disturbing
# work carries high risk regardless of income; unemployed/disabled carry
# low occupational exposure (no workplace), independent of their income
# situation.
ENVIRONMENT_PROBS_BY_OCCUPATION = {
    "outdoor_exposure": [0.15, 0.30, 0.55],
    "indoor_service":   [0.70, 0.20, 0.10],
    "unemployed":       [0.60, 0.25, 0.15],
    "disabled":         [0.65, 0.20, 0.15],
}

# P(occupation-mention-risk level | occupation_type), for the `occupation`
# SDoH column itself (how likely a clinical note's occupation mention
# reads as risk-indicating). Unemployed/disabled are more likely to be
# flagged as risk-indicating mentions than either employed category.
OCCUPATION_RISK_PROBS_BY_OCCUPATION = {
    "outdoor_exposure": [0.50, 0.35, 0.15],
    "indoor_service":   [0.55, 0.35, 0.10],
    "unemployed":       [0.15, 0.35, 0.50],
    "disabled":         [0.10, 0.30, 0.60],
}


def generate_synthetic_patients(n_patients: int = 800, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic Valley Fever patient dataset with the locked,
    documented correlation structure described in the module docstring.
    Returns a DataFrame with patient_id and occupation_type (latent,
    non-feature) as extra columns alongside the 20 modeled features.
    """
    rng = np.random.default_rng(seed)
    n = n_patients

    patient_id = np.arange(1, n + 1)

    # Root variable
    occupation_type = rng.choice(OCCUPATION_TYPES, size=n, p=OCCUPATION_TYPE_PROBS)

    # Branch 1: income, then downstream economic cascade
    income = np.array([
        rng.choice([0, 1, 2], p=INCOME_PROBS_BY_OCCUPATION[occ]) for occ in occupation_type
    ])
    downstream = {
        col: np.array([rng.choice([0, 1, 2], p=DOWNSTREAM_PROBS_BY_INCOME[inc]) for inc in income])
        for col in DOWNSTREAM_COLS_FROM_INCOME
    }

    # Branch 2: environment exposure, independent of income
    environment = np.array([
        rng.choice([0, 1, 2], p=ENVIRONMENT_PROBS_BY_OCCUPATION[occ]) for occ in occupation_type
    ])

    # occupation SDoH column itself (risk-of-mention), driven by occupation_type
    occupation_col = np.array([
        rng.choice([0, 1, 2], p=OCCUPATION_RISK_PROBS_BY_OCCUPATION[occ]) for occ in occupation_type
    ])

    # Remaining SDoH: no documented mechanism, stay independent random
    social_support = rng.integers(0, 3, size=n)
    neighborhood = rng.integers(0, 3, size=n)

    # Symptoms: fully independent of all SDoH (locked Option A)
    symptoms = {col: rng.integers(0, 2, size=n) for col in SYMPTOM_COLS}

    data = {"patient_id": patient_id, "occupation_type": occupation_type}
    data.update(symptoms)
    data["housing"] = downstream["housing"]
    data["occupation"] = occupation_col
    data["transportation"] = downstream["transportation"]
    data["income"] = income
    data["social_support"] = social_support
    data["environment"] = environment
    data["education"] = downstream["education"]
    data["food"] = downstream["food"]
    data["healthcare_access"] = downstream["healthcare_access"]
    data["neighborhood"] = neighborhood

    df = pd.DataFrame(data)
    return df


if __name__ == "__main__":
    df = generate_synthetic_patients()
    df.to_csv("outputs/synthetic_patients.csv", index=False)
    print(f"Generated {len(df)} synthetic patients.")
    print(df.head())
    print("\nOccupation type distribution:")
    print(df["occupation_type"].value_counts())
    print("\nSanity check - mean income risk by occupation_type (should show unemployed/disabled higher):")
    print(df.groupby("occupation_type")["income"].mean())
    print("\nSanity check - mean environment risk by occupation_type (should show outdoor_exposure higher):")
    print(df.groupby("occupation_type")["environment"].mean())
