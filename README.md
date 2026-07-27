# Valley Fever Patient Grouping

## Overview

I built a clustering program to group synthetic Valley Fever patients by symptoms and social determinants of health (SDoH), using this lab's own data extraction scheme from its February 2026 symposium poster. I compare three methods on the same synthetic dataset: PCA + K-means, Latent Class Analysis (LCA), and Latent Class Regression (LCR).

## What I Built

1. **PCA + K-means**, run on the synthetic data in this exercise.
2. **LCA (Latent Class Analysis)**, the method I'd actually use on real EHR data, run here on the same synthetic data only because real data isn't available yet.
3. **LCR (Latent Class Regression)**, which runs only in synthetic mode, since it depends on a ground-truth covariate (`occupation_type`) that only exists because I built the data myself. It performs a formal significance test of whether discovered classes recover that known truth, the one hypothesis-tested validation step in this program.

## Cross-Method Agreement

PCA+K-means and LCA select their number of groups by unrelated criteria (an elbow heuristic on inertia vs. BIC), so they don't necessarily land on the same count, and here they don't: **PCA+K-means selects k=3. LCA selects 2.** The right comparison isn't "do they agree," it's how much their actual patient-level groupings overlap, measured with Adjusted Rand Index (well-defined even when group counts differ): **0.487, moderate agreement, not convergence.** Both methods are also being checked against ground truth I designed myself, not independent real-world truth, so 0.487 is evidence of internal consistency between two methods I built, not external validation.

## Why Three Methods, Not One

**PCA + K-means fixed a real problem, but the fix has two real costs.**

First, the noise problem it fixed: running K-means on all 20 standardized variables let one independent, random symptom (fatigue) drive a spurious 100 percent pure split between two clusters, since K-means treats every dimension as equally important regardless of whether it carries real signal. Reducing to the top principal component fixed this, verified by checking the loadings, not just by the score improving.

Second: **the metric that says n=1 is the best choice, silhouette score, is structurally biased toward lower dimensionality.** Collapsing to a single axis makes tight-looking separation mechanically easier to achieve almost regardless of whether that axis captures the real signal, since separating clusters in 1D is an easier optimization than in 20D. Checking the PCA loadings (confirming PC1 concentrates real, correlated SDoH signal rather than noise) is corroborating evidence, not proof, that n=1 wasn't chosen for the wrong reason. This is a real limitation of using silhouette as the deciding criterion here, not just a footnote.

**Third, and more fundamental: collapsing to one axis throws away the multi-domain structure that makes this an SDoH problem in the first place.** The exercise is about housing, employment, education, social support, and access to care as distinct domains. Two patients who are at-risk on completely different domains, housing-insecure but employed, versus food-insecure but housed, can land at a similar PC1 coordinate and get the same cluster label, since PC1 is one scalar summary, not a representation that keeps domains distinguishable. The PCA+K-means result answers "how much overall SDoH risk does this patient carry," not "which specific domain is this patient at risk in." That's a real cost, not a free win.

**This is why I also built LCA and LCR, which don't share this cost.** LCA clusters directly on all 20 dimensions, with no reduction, so it can in principle distinguish patients across different domain combinations. I chose it because the published literature on real, EHR-collected SDoH data converges on LCA specifically because SDoH factors have documented collinearity, and because it selects the number of classes using BIC, a real statistical criterion, rather than an elbow heuristic.

**LCR goes one step further: it formally tests whether class membership recovers a known truth.** Using `occupation_type`, the generative variable behind the synthetic data, as a covariate, it runs a bootstrap-based significance test on whether that covariate predicts class membership. My first attempt at this came back not significant (p around 0.08-0.09), which was suspicious given the relationship was built in deliberately. The cause: I'd encoded `occupation_type`, a nominal variable with no natural order, as a single linear number, the same nominal-versus-ordinal mistake that shows up any time a categorical variable gets treated as numeric. Dummy-coding it properly resolved this: two of three categories came back highly significant (p < 0.0001).

**One limitation of this result worth stating directly: it's a weaker test than "p < 0.0001" sounds like.** `occupation_type` isn't an arbitrary external label, it's the deterministic root of 8 of the 20 features LCR clusters on (income and its five downstream cascades, plus environment, plus the `occupation` column itself), via the conditional probability tables in `data_generator.py`. Recovering a variable that directly generated most of the correlated signal in the feature set is closer to a check that the method isn't broken than a strong test of it. A more meaningful test on real data would use a covariate that's correlated with, but not directly generative of, the clustering features.

## What "Grounded in Citations" Actually Means Here

The correlation structure in the synthetic data (occupation type driving income and environment along two separate paths) is directed by real sources: CDC's Healthy People 2030 framework, and OSHA/CDPH guidance on occupational Valley Fever exposure. To be precise about what those citations actually support: **they justify the qualitative direction of a relationship** (outdoor work correlates with exposure risk; low income cascades toward housing, food, and transportation risk). **They say nothing about the specific numbers used** (why income risk probabilities are [0.45, 0.35, 0.20] for one occupation type rather than any other triple). Those exact numbers are invented, in the same sense that the "purely random" variables are invented. The real difference is that one category has literature-grounded direction and the other doesn't, not that one category's numbers are empirically validated and the other's aren't.

## How I Validated My Clusters

- **Silhouette score** (K-means): with the structural bias toward low dimensionality noted above.
- **Stability check**: agreement (Adjusted Rand Index) across two overlapping 90 percent resamples.
- **BIC** (LCA): the statistical criterion for choosing the number of classes. One gap worth flagging: I swept class counts 2 through 6, and BIC increased monotonically over that whole range (2 classes scored best, 6 worst). I never tested `n=1` (no class structure at all). A monotonic trend like that is exactly the pattern that should prompt checking whether an even simpler baseline beats every option tried, and I haven't run that check yet. I'm stating it as an open question rather than resolving it with an answer I haven't verified.
- **A noise diagnostic**: scans every symptom column for any near-perfect split against the group assignment, run on every method.
- **Bootstrap significance testing** (LCR): the one formal hypothesis test in this project, checking whether class membership significantly recovers a known true covariate.

**All of this validation is internal to a dataset whose generative process I designed myself.** Cross-method agreement and even LCR's formal significance test are checked against ground truth I invented, not independent, real-world truth. That's a genuinely weaker claim than it might sound like at first: LCR shows the methods can recover a pattern I know is there, which is a real, useful sanity check on the methodology, but it is not evidence these methods would find anything true about real patients.

## Translating Cluster Profiles Into Actual Usefulness

Every metric above answers "is this clustering mathematically self-consistent." None of them answer the assignment's actual question: would a clinician or case worker do anything differently because of this grouping. I built `outputs/*_action_guide.txt` files that translate each cluster's raw profile (in `outputs/*_profile.csv`) into a concrete, plain-language action, using simple, transparent threshold rules (see `ACTION_RULES` in `main.py`). For example, the PCA+K-means run's highest-risk group (elevated income, housing, food, transportation, and healthcare access risk) translates to: prioritize referral to income and benefits support, coordinate with housing services, and consider proactive outreach specifically because this group may be under-tested for Valley Fever due to access barriers, not lower actual symptom burden, echoing this group's own prior published finding that diagnostic delays are tied to care-seeking patterns, not symptoms alone. These threshold rules are illustrative, not a validated clinical decision tool, but they exist specifically to answer the assignment's explicit question about usefulness, not just internal statistical validity.

## Limitations and Responsible Use

Everything above evaluates whether the clustering is statistically self-consistent. That's a different question from whether it would be responsible to act on these groups in the real world:

- **Re-identification risk.** On a real, likely much smaller regional patient cohort than this 800-patient synthetic set, a cluster defined by a specific combination of housing/income/employment risk could be small enough that group membership itself is identifying. Cluster sizes and any output tied to them would need a minimum-cell-size check before sharing outside the research team.
- **Proxy risk.** SDoH variables (income, housing, neighborhood, employment) are known to correlate with race and ethnicity in the U.S. even when race is never an input feature. A clustering that looks purely socioeconomic can still function as a proxy for protected characteristics. Before this kind of grouping informed real outreach decisions, it would need a fairness audit checking whether cluster assignment correlates with demographic variables not used to build it.
- **No clinical validation of the action guide.** `ACTION_RULES` in `main.py` are illustrative threshold rules, not a validated decision tool. They should not inform real outreach or referral decisions without review by the clinical/public-health team and, if used with real patient data, without IRB oversight.
- **Human-in-the-loop, not automated action.** Any real deployment should treat cluster output as a prioritization signal for a person to review, not as a trigger for automated outreach.

## How to Run It

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

python3 main.py                          # synthetic data, all three methods
python3 main.py --input real_data.csv    # real data; LCR step is skipped automatically
```

Random seed is fixed (42). Class assignment and BIC-selected class counts (PCA+K-means, LCA, LCR) are exactly reproducible under this seed; this has not been independently verified across multiple machines or environments. LCR's bootstrap significance test is not exactly reproducible: `StepMix.bootstrap_stats()` takes no seed parameter, so exact beta and p-values shift slightly run to run. Which covariates come back significant has been stable across the runs I've done (`occupation_indoor_service` and `occupation_outdoor_exposure` significant, `occupation_unemployed` not), but treat the specific beta/p-value digits as approximate, not exact. `data_loader.py` validates schema, corrects out-of-range values, excludes patients too sparse to responsibly impute, and mode-imputes (not mean-imputes, since these are ordinal categories) any remaining gaps, with every decision logged to `outputs/data_load_report.json`.

## References

- Pu, J., Donovan, F. M., Ellingson, K., Leroy, G., Stone, J., Bedrick, E., & Galgiani, J. N. (2020). Clinician Practice Patterns that Result in the Diagnosis of Coccidioidomycosis Before or During Hospitalization. *Clinical Infectious Diseases*, 73(7), E1587 to E1593. https://doi.org/10.1093/cid/ciaa739
- Zoha, A., Potla, M., Leroy, G., Donovan, F., Kandala, S. S., Wei, F., & Jin, X. Overcoming Annotation and Privacy Bottlenecks: LLM Labeled Synthetic Data for Augmenting Valley Fever Symptom Extraction. Poster, AI Health Innovation Symposium, University of Arizona, February 25, 2026.
- CDC, Healthy People 2030. Social Determinants of Health, Economic Stability domain.
- OSHA and California Department of Public Health guidance on occupational Coccidioides exposure.
- Studies applying Latent Class Analysis to real EHR-collected SDoH data (e.g. the PRAPARE instrument) for patient phenotyping.
