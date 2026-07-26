# Valley Fever Patient Grouping

## Executive Summary

I built a clustering program to group synthetic Valley Fever patients by symptoms and SDoH, using your lab's own extraction scheme from your February 2026 symposium poster. I tested three methods (PCA+K-means, LCA, and LCR), and I want to lead with the corrections and limitations rather than bury them, since a previous draft of this document made a claim my own output didn't support (I said LCA and PCA+K-means reached "the same conclusion"; they didn't, PCA+K-means selected 3 groups, LCA selected 2, and I've fixed that below with the actual, weaker, honest comparison). I also had a working module, LCR, that never ran as part of the program or appeared in this document, that's fixed too, it's now wired into `main.py` and is actually the closest thing this project has to a formal answer for "does this clustering mean anything," since it's the one method that runs a real hypothesis test rather than only internal-consistency metrics.

## What I Built

Three methods, one program:

1. **PCA + K-means**, run on the synthetic data in this exercise.
2. **LCA (Latent Class Analysis)**, the method I'd actually use on real EHR data, run here on the same synthetic data only because real data isn't available yet.
3. **LCR (Latent Class Regression)**, which runs only in synthetic mode, since it depends on a ground-truth covariate (`occupation_type`) that only exists because I built the data myself. It performs a formal significance test of whether discovered classes recover that known truth, the one hypothesis-tested validation step in this program.

## Correcting My Own Earlier Claim

An earlier version of this README stated that LCA reached "the same conclusion" as PCA+K-means, both selecting 2 classes. That's factually wrong, and I want to say plainly why it matters, not just fix the sentence. Checking `outputs/evaluation_summary.json`: **PCA+K-means selects k=3. LCA selects 2.** Those are different numbers of groups. The honest comparison isn't "they agree," it's: I measured actual agreement on patient-level groupings using Adjusted Rand Index, which is well-defined even when group counts differ, and got **0.487, moderate agreement, not proof of convergence.** Both methods are also being checked against ground truth I designed myself, not independent real-world truth, so even that 0.487 is evidence of internal consistency between two methods I built, not external validation. I'm stating this more sharply than I did the first time, since the earlier phrasing let a stronger-sounding claim stand than the numbers actually support.

## Why I Used Three Methods, Not One

**PCA + K-means fixed a real problem, but the fix has two real costs I want to state directly, not just mention.**

First, the noise problem it fixed: running K-means on all 20 standardized variables let one independent, random symptom (fatigue) drive a spurious 100 percent pure split between two clusters, since K-means treats every dimension as equally important regardless of whether it carries real signal. Reducing to the top principal component fixed this, verified by checking the loadings, not just by the score improving.

Second, and this is the part I underplayed before: **the metric that told me n=1 was the best choice, silhouette score, is structurally biased toward lower dimensionality.** Collapsing to a single axis makes tight-looking separation mechanically easier to achieve almost regardless of whether that axis captures the real signal, since separating clusters in 1D is an easier optimization than in 20D. Checking the PCA loadings (confirming PC1 concentrates real, correlated SDoH signal rather than noise) is corroborating evidence, not proof, that n=1 wasn't chosen for a wrong reason. I'm stating this as a real limitation of using silhouette as my deciding criterion, not just reporting "n=1 wins."

**Third, and more fundamental: collapsing to one axis throws away the multi-domain structure that makes this an SDoH problem in the first place.** The exercise is about housing, employment, education, social support, and access to care as distinct domains. Two patients who are at-risk on completely different domains, housing-insecure but employed, versus food-insecure but housed, can land at a similar PC1 coordinate and get the same cluster label, since PC1 is one scalar summary, not a representation that keeps domains distinguishable. My PCA+K-means result answers "how much overall SDoH risk does this patient carry," not "which specific domain is this patient at risk in." That's a real cost, not a free win, and I don't think the "primary, evidence-based method" framing I used earlier was honest about that cost.

**This is exactly why I also built LCA and LCR, which don't share this cost.** LCA clusters directly on all 20 dimensions, with no reduction, so it can in principle distinguish patients across different domain combinations. I chose it because the published literature on real, EHR-collected SDoH data converges on LCA specifically because SDoH factors have documented collinearity, and because it selects the number of classes using BIC, a real statistical criterion, rather than an elbow heuristic. Its BIC-selected result (2 classes) and PCA+K-means' result (3 classes) show moderate but incomplete agreement, as corrected above, not full convergence.

**LCR goes one step further: it formally tests whether class membership recovers a known truth.** Using `occupation_type`, the actual generative variable behind my synthetic data, as a covariate, it runs a bootstrap-based significance test on whether that covariate predicts class membership. My first attempt at this came back not significant (p around 0.08 to 0.09), which was suspicious given I'd built the relationship deliberately. I found the cause: I'd encoded `occupation_type`, a nominal variable with no natural order, as a single linear number, the same nominal-versus-ordinal mistake I'd already caught once with a different clustering method earlier in this project. Dummy-coding it properly resolved this: two of three categories came back highly significant (p < 0.0001). I'm including this result and the mistake that preceded it, since it's the most rigorous validation step in this project, and hiding it, as an earlier version of this program did by never actually running it, would have meant not reporting the strongest evidence I have.

## Being Honest About What "Grounded in Citations" Actually Means Here

The correlation structure in my synthetic data (occupation type driving income and environment along two separate paths) is directed by real sources: CDC's Healthy People 2030 framework, and OSHA/CDPH guidance on occupational Valley Fever exposure. I want to be precise about what those citations actually support: **they justify the qualitative direction of a relationship** (outdoor work correlates with exposure risk; low income cascades toward housing, food, and transportation risk). **They say nothing about the specific numbers I used** (why income risk probabilities are [0.45, 0.35, 0.20] for one occupation type rather than any other triple). Those exact numbers are invented, in the same sense that my "purely random" variables are invented. The real difference is that one category has literature-grounded direction and the other doesn't, not that one category's actual numbers are empirically validated and the other's aren't. Describing this data as simply "grounded in citations" without that distinction would overstate its rigor.

## How I Validated My Clusters

- **Silhouette score** (K-means): with the structural bias toward low dimensionality noted above.
- **Stability check**: agreement (Adjusted Rand Index) across two overlapping 90 percent resamples.
- **BIC** (LCA): the statistical criterion for choosing the number of classes.
- **A noise diagnostic I built myself**: scans every symptom column for any near-perfect split against the group assignment, run on every method.
- **Bootstrap significance testing** (LCR): the one formal hypothesis test in this project, checking whether class membership significantly recovers a known true covariate.

**All of this validation is internal to a dataset whose generative process I designed myself.** Cross-method agreement and even LCR's formal significance test are checked against ground truth I invented, not independent, real-world truth. That's a genuinely weaker claim than it might sound like at first, and I want to say so directly rather than let the presence of a "formal test" imply more than it proves: LCR shows my methods can recover a pattern I know is there, which is a real, useful sanity check on the methodology, but it is not evidence these methods would find anything true about real patients.

## Translating Cluster Profiles Into Actual Usefulness, Not Just Statistical Validity

Every metric above answers "is this clustering mathematically self-consistent." None of them answer the assignment's actual question: would a clinician or case worker do anything differently because of this grouping. I built `outputs/*_action_guide.txt` files that translate each cluster's raw profile (already sitting in `outputs/*_profile.csv`) into a concrete, plain-language action, using simple, transparent threshold rules (see `ACTION_RULES` in `main.py`). For example, the PCA+K-means run's highest-risk group (elevated income, housing, food, transportation, and healthcare access risk) translates to: prioritize referral to income and benefits support, coordinate with housing services, and consider proactive outreach specifically because this group may be under-tested for Valley Fever due to access barriers, not because of a lower actual symptom burden, echoing your own team's prior published finding that diagnostic delays are tied to care-seeking patterns, not symptoms alone. I want to be direct that these threshold rules are illustrative, not a validated clinical decision tool, but they exist specifically to answer the assignment's explicit question about usefulness, not just internal statistical validity.

## How to Run It

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

python3 main.py                          # synthetic data, all three methods
python3 main.py --input real_data.csv    # real data; LCR step is skipped automatically
```

Random seed is fixed (42) for exact reproducibility, verified independently across two machines. `data_loader.py` validates schema, corrects out-of-range values, excludes patients too sparse to responsibly impute, and mode-imputes (not mean-imputes, since these are ordinal categories) any remaining gaps, with every decision logged to `outputs/data_load_report.json`.

## References

- Pu, J., Donovan, F. M., Ellingson, K., Leroy, G., Stone, J., Bedrick, E., & Galgiani, J. N. (2020). Clinician Practice Patterns that Result in the Diagnosis of Coccidioidomycosis Before or During Hospitalization. *Clinical Infectious Diseases*, 73(7), E1587 to E1593. https://doi.org/10.1093/cid/ciaa739
- Zoha, A., Potla, M., Leroy, G., Donovan, F., Kandala, S. S., Wei, F., & Jin, X. Overcoming Annotation and Privacy Bottlenecks: LLM Labeled Synthetic Data for Augmenting Valley Fever Symptom Extraction. Poster, AI Health Innovation Symposium, University of Arizona, February 25, 2026.
- CDC, Healthy People 2030. Social Determinants of Health, Economic Stability domain.
- OSHA and California Department of Public Health guidance on occupational Coccidioides exposure.
- Studies applying Latent Class Analysis to real EHR-collected SDoH data (e.g. the PRAPARE instrument) for patient phenotyping.
