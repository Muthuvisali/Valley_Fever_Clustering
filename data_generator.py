"""
data_generator.py

Generates a synthetic Valley Fever patient dataset using the SAME schema
structure as this research group's own current work (A. Zoha, M. Potla,
G. Leroy, F. Donovan, et al., "Overcoming Annotation and Privacy
Bottlenecks: LLM-Labeled Synthetic Data for Augmenting Valley Fever
Symptom Extraction", AI Health Innovation Symposium, University of
Arizona, Feb 25, 2026):

  - 10 symptoms, binary presence/absence (as extracted from clinical text
    in the lab's actual pipeline): fever, fatigue, night_sweats,
    weight_loss, cough, shortness_of_breath, chest_pain, headache, rash,
    body_aches

  - 10 SDoH categories, each labeled on the lab's own 3-level ordinal
    scheme: 0 = not mentioned, 1 = mentioned without risk, 2 =
    risk-indicating mention. Categories: housing, occupation,
    transportation, income, social_support, environment, education, food,
    healthcare_access, neighborhood

DESIGN CHOICE / ASSUMPTION (stated explicitly, not hidden):
All variables are drawn independently at random within their real,
documented ranges. There is no built-in correlation structure between
symptoms and SDoH factors. This means clusters found here validate that
the clustering METHODOLOGY works correctly on data shaped like the real
thing, not that the clusters reflect a genuine clinical finding. Real
deployment would require the lab's actual annotated EHR sentences (per
their own pipeline), not synthetic data.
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


def generate_synthetic_patients(n_patients: int = 800, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic Valley Fever patient dataset matching the real
    schema used in this research group's own symptom/SDoH extraction
    pipeline.

    Symptom columns: binary 0/1 (absent/present).
    SDoH columns: ordinal 0/1/2 (not mentioned / mentioned without risk /
    risk-indicating mention), matching the lab's own annotation scheme.

    Returns a DataFrame with patient_id as the first column.
    """
    rng = np.random.default_rng(seed)

    patient_id = np.arange(1, n_patients + 1)

    data = {"patient_id": patient_id}

    for col in SYMPTOM_COLS:
        data[col] = rng.integers(0, 2, size=n_patients)  # binary 0/1

    for col in SDOH_COLS:
        data[col] = rng.integers(0, 3, size=n_patients)  # ordinal 0/1/2

    df = pd.DataFrame(data)
    return df


if __name__ == "__main__":
    df = generate_synthetic_patients()
    df.to_csv("outputs/synthetic_patients.csv", index=False)
    print(f"Generated {len(df)} synthetic patients.")
    print(df.head())
    print("\nColumn dtypes:")
    print(df.dtypes)

