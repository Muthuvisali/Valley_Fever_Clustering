# Valley Fever Patient Grouping

A synthetic data clustering pipeline built for the GRA programming exercise (Project Option 2), designed to mirror the actual symptom and SDoH extraction scheme used in Prof. Gondy Leroy's own research group.

## 1. Why this exercise matters, beyond the assignment itself

Valley Fever (coccidioidomycosis) affects roughly 19,000 Americans annually, and 60 to 80 percent of cases go unrecognized because symptoms overlap heavily with ordinary community acquired pneumonia. This research group's own prior work found that diagnostic delays are tied not only to symptoms but to clinician testing behavior and how patients access care (Pu et al., 2020). Their current work states an explicit next step: combine symptom and SDoH features to develop patient phenotypes using clustering, in order to alert physicians as to which patients should be tested for VF (Zoha, Potla, Leroy, Donovan, et al., AI Health Innovation Symposium, University of Arizona, Feb 25, 2026).

This project is a small, honest, synthetic data proof of concept for that real goal.

## 2. Why clustering, and not another technique

The task asks for automatically created groups of patients that are similar to each other and distinct from other groups. Several alternative unsupervised and supervised approaches were considered and rejected for specific, stated reasons rather than by default:

- **Rule based logical grouping** was rejected because it requires a human to already know which variable combinations define a meaningful group. With 20 variables interacting, hand picking thresholds is an assumption dressed up as logic, not discovery.
- **Association Rule Mining** was rejected because it outputs overlapping rules about attribute combinations, not a clean partition where every patient belongs to exactly one group. The task explicitly asks for groups, a partition, which ARM does not produce.
- **Dimensionality reduction alone (PCA, t SNE, etc.)** was rejected as a standalone answer because it produces continuous coordinates, not discrete group labels. It can support clustering as a preprocessing step (see Section 5), but does not itself answer the question asked.
- **Supervised learning** was rejected because it requires a known label to train against (for example, a confirmed VF diagnosis outcome). No such label exists in this data or in the problem statement. The entire point of this task is that the groups are unknown and need to be discovered, which is the definition of an unsupervised problem.
- **Reinforcement learning** was rejected because there is no sequential decision process, no agent, action, or reward signal, only a static table of patient records.

Clustering is also the technique this research group has stated it intends to use for exactly this purpose, which further supports the choice.

## 3. Data: synthetic generation and stated assumptions

Real patient data was not available for this exercise, so a synthetic dataset of 800 patients was generated. The schema exactly matches this lab's own extraction scheme:

- **10 binary symptoms** (present or absent): fever, fatigue, night sweats, weight loss, cough, shortness of breath, chest pain, headache, rash, body aches
- **10 SDoH categories**, each scored on the lab's own 3 level ordinal scheme (0 = not mentioned, 1 = mentioned without risk, 2 = risk indicating mention): housing, occupation, transportation, income, social support, environment, education, food, healthcare access, neighborhood

### 3.1 Correlation structure (version 2 design)

An earlier version of this pipeline generated every variable independently at random. That version is preserved in the git history as a deliberate baseline, but it produced data with no real relationships between variables at all, which is not how SDoH factors behave in reality. The current version builds in a documented correlation structure grounded in cited sources, rather than inventing an arbitrary one:

- A latent variable, `occupation_type` (outdoor exposure, indoor service, unemployed, disabled), drives two independent branches. It is included in the output CSV for transparency but is not one of the 20 modeled feature columns and is excluded from clustering.
- **Branch 1, economic pathway:** `occupation_type` drives `income`, which in turn drives `housing`, `food`, `transportation`, `education`, and `healthcare_access`. This reflects the CDC Healthy People 2030 framework, which groups income, employment, and poverty under a single Economic Stability domain because they are treated as interdependent.
- **Branch 2, exposure pathway:** `occupation_type` independently drives `environment`. This reflects OSHA and California Department of Public Health guidance stating that outdoor, soil disturbing occupations (construction, agriculture, and similar) carry elevated Valley Fever exposure risk regardless of income, since infection occurs from inhaling fungal spores released when soil is disturbed. The two branches are deliberately independent, so a construction worker and an indoor service worker can share an income tier while differing sharply on exposure risk.
- `social_support` and `neighborhood` remain purely independent random, since no specific documented mechanism connects them to occupation the way income and environment have been shown to.
- **All 10 symptom columns remain fully independent of every SDoH variable.** Linking environmental exposure risk to respiratory symptom likelihood would be clinically plausible, but the specific correlation strength would be invented rather than sourced. Keeping symptoms independent means every number in this design traces to either genuine randomness or a cited source, with nothing invented in between. This is named here explicitly as a real world extension, not silently omitted (see Section 8).

Every probability table used to implement this structure is written as a named constant in `data_generator.py`, not a buried number, so each one is traceable and defensible on its own.

### 3.2 What was considered and intentionally left out of the current design

During design, several additional, real mechanisms were identified and are worth naming honestly rather than silently ignoring:

- **Household or take home exposure:** OSHA guidance confirms that Coccidioides spores can be carried home on a worker's clothing and equipment, creating exposure risk for household members regardless of their own occupation. This would require modeling household relationships, which is outside the current 20 variable, one row per patient schema, and is listed as a real world extension.
- **Employer size and safety culture:** whether an employer provides PPE, changing facilities, or clothing protocols plausibly moderates take home exposure risk. This is a reasonable extrapolation from general occupational safety patterns, but no source verifying a company size specific effect for Valley Fever was found, so it was not built into the generator to avoid presenting an unverified claim as established fact.

## 4. Clustering approach

### 4.1 Why K-means over K-Prototypes

An earlier design used K-Prototypes, appropriate for data mixing continuous variables with true unordered nominal categories. Once the real schema was adopted (all variables binary or 3 level ordinal, none unordered nominal), K-Prototypes' categorical distance component would discard real ordering information (treating the distance between risk level 0 and 2 as no different from 0 and 1). K-means on standardized numeric encoded data respects that ordering directly, so it became the primary method. K-Modes (Huang, 1997), which treats the same values as unordered nominal categories, is used as a deliberate comparison baseline specifically to demonstrate what is lost by discarding order, rather than only asserting it matters.

### 4.2 Pipeline stages

1. Standardize all 20 features (K-means primary path) and separately cast them to string type to force nominal treatment (K-Modes baseline path).
2. Fit K-means across k = 2 through 7 and select k via the elbow method (largest curvature in the inertia curve).
3. Fit the final K-means model at the selected k, then evaluate.
4. Fit K-Modes at the same k for direct comparison.
5. **Diagnostic step:** automatically scan every symptom column for a near perfect split against the cluster assignment (greater than 95 percent purity in any cell). This caught a real problem, described in Section 5.
6. Fit PCA followed by K-means as a documented fix to that problem.
7. Fit DBSCAN on the same PCA reduced space as a third alternative, tested for its outlier flagging property.
8. Produce cluster profiles (mean of every raw variable per cluster) for clinical interpretability, plus all visualizations.

## 5. A real finding: noise driven clustering, and how it was caught and addressed

Running K-means directly on all 20 standardized variables produced a cluster assignment where one independent, uncorrelated symptom variable (`fatigue`) achieved a **100 percent pure split** between two of the clusters, while the actual injected SDoH signal (the outdoor versus indoor exposure distinction) barely differed between those same two clusters. This is a genuine, demonstrated risk in clustering high dimensional data that mixes real signal with independent noise: K-means treats every standardized dimension as equally important, with no concept of which variables are clinically meaningful. A noise variable that happens to split roughly evenly can look, mathematically, just as attractive to minimize inertia as a real signal.

**The fix:** PCA was applied before clustering, reducing the 20 variables to their top 2 principal components before running K-means. This was not a default choice, it was tested and verified: PC1 (12.3 percent of total variance, by far the largest single component) loads almost entirely on the real economic block (income, healthcare access, food, transportation, housing, education), while independent noise symptoms spread thin across many smaller components with no single noise variable able to dominate a truncated 2 component space. Silhouette score improved from 0.062 to 0.368, and the fatigue perfect split disappeared entirely.

**An important limitation of this fix, caught by inspecting the PCA loadings directly rather than trusting the improved silhouette score alone:** the exposure pathway (`environment`), the branch most directly tied to Valley Fever's actual transmission mechanism, does not load meaningfully on either PC1 or PC2 (loadings of -0.06 and 0.04). It loads most heavily on PC5, a component discarded by the 2 component reduction. In other words, **the fix successfully suppressed noise but appears to have also suppressed the disease specific exposure signal**, leaving the resulting 3 clusters describing economic tier differences rather than exposure risk differences. This tradeoff is stated here honestly rather than hidden behind an improved headline number, and is listed as an open question in Section 8.

## 6. Alternative tested: DBSCAN

DBSCAN was tested on the same PCA reduced space because of its outlier flagging property (points that do not fit a dense region are explicitly labeled as noise rather than forced into the nearest cluster) and because it does not require specifying k in advance. Across three eps values chosen from the standard k distance graph method, DBSCAN's best silhouette score (0.124) did not outperform PCA plus K-means (0.368), and its result was highly sensitive to the eps parameter (silhouette ranged from negative 0.25 to positive 0.12 depending on the value chosen), with no equivalent to K-means' elbow method for choosing it in a principled way. This is consistent with the data's likely generative structure: a small number of discrete, roughly compact, occupation driven subpopulations, which is the shape K-means is suited for, not the density separated, arbitrarily shaped clusters DBSCAN is designed to find. The 31 patients DBSCAN flagged as outliers at its most conservative setting were checked directly and did not show a clinically distinct profile beyond what small sample noise would explain, so this alternative is reported as a properly reasoned negative result rather than a success.

## 7. Evaluation methodology

Cluster quality was assessed using four complementary approaches, since no single number is sufficient:

| Method | What it checks | Result |
|---|---|---|
| Silhouette score (Euclidean, on standardized data; Gower distance for the nominal K-Modes baseline) | Internal separation: are points closer to their own cluster than to others | 0.062 (raw K-means), 0.054 (K-Modes), 0.368 (PCA plus K-means), 0.124 (best DBSCAN) |
| Stability check (Adjusted Rand Index across two overlapping 90 percent resamples) | Reproducibility: does the same grouping emerge under small data perturbations | 0.251 (raw K-means, weak to moderate), 0.956 (PCA plus K-means, very strong) |
| Cross algorithm agreement (Adjusted Rand Index, K-means versus K-Modes) | Robustness to modeling choices, not just to resampling | 0.174, indicating meaningful sensitivity to whether ordinal structure is respected |
| Automated noise diagnostic (per symptom cluster purity scan) | Whether an unrelated variable is silently driving the split | Caught `fatigue` at 100 percent purity in the raw run, resolved after the PCA fix |

Elbow selected inertia was used only to choose k, since inertia mechanically decreases as k increases and therefore is not itself a quality measure. Davies-Bouldin and Calinski-Harabasz indices were considered but not computed, since they were expected to tell a similar story to silhouette on this data and time was allocated instead to the diagnostic and PCA investigation, which surfaced a more substantive finding.

External validation (comparing clusters against confirmed VF diagnosis outcomes) was not possible, since no real outcome labels exist for synthetic patients. This is the natural next step once real, labeled EHR data becomes available.

## 8. Cluster profiles and clinical usefulness

Cluster profiles (mean of each raw variable per cluster, reported in `outputs/cluster_profiles.csv`) describe three groups differentiated primarily along the economic axis:

- **Cluster 1** (income 1.86, housing 1.46, food 1.51, healthcare access 1.48): patients facing multiple economic access barriers, who may be tested for VF less often simply due to reduced healthcare contact, independent of their actual symptom burden.
- **Cluster 2** (income 0.40, housing 0.60, generally low SDoH risk): economically stable patients.
- **Cluster 0** (income 0.85, in between): a moderate risk group.

As noted in Section 5, none of these three clusters is primarily distinguished by `environment`, so this specific clustering is best described as separating patients by economic access risk, useful for the diagnostic delay mechanism described by this lab's own prior work (Pu et al., 2020), but not yet by occupational exposure risk, which would require either more principal components or an alternative dimensionality reduction approach that preserves both branches.

**True usefulness validation would require either clinician review of these profiles or real confirmed diagnosis outcomes, neither of which is possible with synthetic data.** This limit is stated here explicitly rather than implied.

## 9. Limitations, stated plainly

- Symptom variables are independent of all SDoH variables by design. A more advanced version could link environmental exposure to respiratory symptom likelihood, but no verified correlation strength exists to use, so this was left as random rather than invented.
- The PCA plus K-means fix, while resolving the noise driven clustering problem, appears to primarily capture the economic branch and not the exposure branch (Section 5). This is an open methodological question, not a resolved one.
- Household or take home spore exposure and employer safety culture as moderators of exposure risk are real, documented mechanisms not built into this generator, listed here as real world extensions.
- All correlation strengths (the specific probabilities used in `data_generator.py`) are reasonable, documented assumptions, not fitted to real data, since no real data was available.
- K-means computes cluster centroids as averages, which can land on non integer values (for example, 1.34) for variables that only ever take values 0, 1, or 2 in reality. This does not invalidate the grouping but means centroids should be read as central tendencies, not as real patient profiles.

## 10. How to run

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
python3 main.py
```

All outputs are written to `outputs/`. The random seed is fixed (42), so results are exactly reproducible; this was verified independently across two separate machines during development.

## 11. References

- Pu, J., Donovan, F. M., Ellingson, K., Leroy, G., Stone, J., Bedrick, E., & Galgiani, J. N. (2020). Clinician Practice Patterns that Result in the Diagnosis of Coccidioidomycosis Before or During Hospitalization. *Clinical Infectious Diseases*, 73(7), E1587 to E1593. https://doi.org/10.1093/cid/ciaa739
- Zoha, A., Potla, M., Leroy, G., Donovan, F., Kandala, S. S., Wei, F., & Jin, X. Overcoming Annotation and Privacy Bottlenecks: LLM Labeled Synthetic Data for Augmenting Valley Fever Symptom Extraction. Poster presented at the AI Health Innovation Symposium, University of Arizona, February 25, 2026.
- CDC, Healthy People 2030. Social Determinants of Health, Economic Stability domain.
- OSHA and California Department of Public Health guidance on occupational exposure to Coccidioides and recommended controls (clothing changes, PPE) to prevent take home exposure.
- Huang, Z. (1997, 1998). Clustering large data sets with mixed numeric and categorical values / Extensions to the k-means algorithm for clustering large data sets with categorical values. (K-Modes / K-Prototypes methodology, considered and superseded per Section 4.1.)
