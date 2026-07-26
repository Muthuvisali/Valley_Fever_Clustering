# Valley Fever Patient Grouping

A small clustering program for the GRA programming exercise (Project Option 2), built around Prof. Gondy Leroy's own research group's real symptom and SDoH extraction scheme (10 binary symptoms, 10 ordinal 0/1/2 SDoH risk scores), found in their February 2026 AI Health Innovation Symposium poster.

## What this does

Two methods, one small program:

1. **PCA + K-means**, used on the synthetic data in this exercise.
2. **LCA (Latent Class Analysis)**, the method intended for real EHR data, run here on the same synthetic data only because real data isn't available yet.

Both are genuinely clustering methods, just from different families: K-means is distance-based, LCA is model-based/probabilistic (the same family as Gaussian Mixture Models). Both produce an unsupervised group assignment per patient with no labels used, which is what the exercise asks for.

## Why two different methods, not one

**PCA + K-means was tested and fixed a real problem, but only under an assumption real data won't give me.** Running K-means directly on all 20 standardized variables let one independent, random symptom variable (fatigue) drive a spurious 100 percent pure split between two clusters, since K-means treats every dimension as equally important regardless of whether it carries real signal. Reducing to the top principal component first fixed this: I checked the loadings and confirmed the top component concentrates the real, correlated SDoH signal, while independent noise spreads thin and gets left behind. A full sweep from 1 to 10 components confirmed n=1 gives the best silhouette (0.573) and the best resampling stability (0.937), so that's what's used here, not an earlier, less rigorous guess of 2 components.

The catch: this fix only works because I know, by construction, that my synthetic symptoms are pure noise. Real symptoms are presumably part of the actual signal this research cares about, so blindly compressing them away on real data risks discarding exactly what matters.

**LCA is what I'd actually use on real data.** The published literature on clustering real, EHR-collected SDoH data converges on LCA, not K-means, specifically because SDoH factors have documented collinearity and LCA models categorical response patterns directly, without needing a variance-based reduction step to avoid noise domination. It also picks the number of classes using BIC, a real statistical criterion, instead of an elbow heuristic. Run on this synthetic data, LCA reached the same conclusion PCA+K-means did (BIC selected 2 classes, zero noise-diagnostic flags), which is a useful cross-check even before real data exists.

## The synthetic data

800 patients, matching the lab's real 20-variable schema. Rather than making every variable independent, income and environment are driven by a hidden occupation type variable (outdoor exposure, indoor service, unemployed, disabled) along two separate paths: an economic path (occupation type to income, which drives housing, food, transportation, education, and healthcare access, per CDC's Healthy People 2030 Economic Stability domain) and an exposure path (occupation type to environment, per OSHA and CDPH guidance that outdoor, soil-disturbing work carries real Valley Fever exposure risk regardless of income). Symptoms are kept fully independent of SDoH, since linking them would mean inventing a correlation strength with no real source behind it.

## Validation

- **Silhouette score** (K-means): how much closer each patient sits to its own cluster versus the next nearest one.
- **Stability check**: refit on two overlapping 90 percent resamples, measure agreement (Adjusted Rand Index) on the common patients.
- **BIC** (LCA): the statistical criterion used to choose the number of classes.
- **A self-built noise diagnostic**, run on both methods: scans every symptom column for any near-perfect split against the final group assignment. This is what originally caught the fatigue problem, and confirms its absence here.

External validation against real diagnosis outcomes wasn't possible, since no such labels exist for synthetic patients. That's the natural next step once real data is available.

## How to run

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

python3 main.py                          # synthetic data
python3 main.py --input real_data.csv    # real data, same two methods, no code changes
```

Random seed is fixed (42) for exact reproducibility. `data_loader.py` validates schema, corrects out-of-range values, excludes patients too sparse to responsibly impute, and mode-imputes (not mean-imputes, since these are ordinal categories) any remaining gaps, with every decision logged to `outputs/data_load_report.json`.

## References

- Pu, J., Donovan, F. M., Ellingson, K., Leroy, G., Stone, J., Bedrick, E., & Galgiani, J. N. (2020). Clinician Practice Patterns that Result in the Diagnosis of Coccidioidomycosis Before or During Hospitalization. *Clinical Infectious Diseases*, 73(7), E1587 to E1593. https://doi.org/10.1093/cid/ciaa739
- Zoha, A., Potla, M., Leroy, G., Donovan, F., Kandala, S. S., Wei, F., & Jin, X. Overcoming Annotation and Privacy Bottlenecks: LLM Labeled Synthetic Data for Augmenting Valley Fever Symptom Extraction. Poster, AI Health Innovation Symposium, University of Arizona, February 25, 2026.
- CDC, Healthy People 2030. Social Determinants of Health, Economic Stability domain.
- OSHA and California Department of Public Health guidance on occupational Coccidioides exposure.
- Studies applying Latent Class Analysis to real EHR-collected SDoH data (e.g. the PRAPARE instrument) for patient phenotyping.
