# Valley Fever Patient Grouping
*Design Choices, Reasoning, and Validation Approach*

## Project Overview

For this exercise I built a clustering pipeline to group synthetic Valley Fever patients based on their symptoms and social determinants of health (SDoH). Before writing any code, I looked into what Prof. Leroy's own lab is actually working on, and I found their AI Health Innovation Symposium poster from February 2026, which uses the exact same 10 symptom and 10 SDoH extraction scheme I ended up building this dataset around.

Their stated next step is combining those two feature sets through clustering to build patient phenotypes that could alert physicians on who should be tested for Valley Fever. I also found their earlier published paper showing that diagnostic delays in coccidioidomycosis are tied not just to symptoms but to how and when patients access care in the first place, which is why I didn't treat the SDoH variables as an afterthought next to the symptoms.

This project is my attempt at a small, honest proof of concept for that real research direction, using synthetic data since I don't have access to real patient records.

## Decisions I Made, and Why

### Why clustering at all

I started by asking myself whether this even needed to be clustering. I considered writing rule based logic instead (if housing is unstable and income is low, put the patient in group X), but that just means I'm deciding the groups in advance, not discovering them, which isn't what "automatically create groups" is asking for.

I also considered Association Rule Mining, since it's unsupervised too, but it outputs overlapping rules about which attributes co-occur, not a clean assignment of each patient into one group, so it doesn't actually answer the question. I thought about whether dimensionality reduction alone could do this, but PCA gives you coordinates, not group labels, so it's not a substitute, just a possible preprocessing step.

I ruled out supervised learning because there's no known correct label for any patient here, nothing to train against, and reinforcement learning because there's no sequence of actions or rewards involved, just a static table of patients. Clustering was the only technique that actually matched what was being asked.

### Why I switched from K-Prototypes to K-means

My first instinct was to use K-Prototypes, since I assumed I'd have a mix of continuous symptom severity scores and true unordered categories like housing type. But once I actually adopted the lab's real annotation scheme, where every SDoH variable is scored 0, 1, or 2 (not mentioned, mentioned without risk, risk indicating), I realized none of my variables were truly unordered anymore, they're all ordinal.

Treating a 0 to 2 risk score as an unordered category throws away real information, since the distance between "not mentioned" and "risk indicating" should count for more than the distance between "not mentioned" and "mentioned without risk." So I switched to K-means on standardized numeric data, which respects that ordering, and kept K-Modes (which treats the same values as unordered categories) as a comparison baseline specifically to show what gets lost when you ignore the order.

### How I built the synthetic data

I didn't have real patient records, so I generated 800 synthetic patients. My first version made every variable fully independent and random, which felt safe but also felt wrong once I actually thought about it, real SDoH factors don't behave independently. So I rebuilt it with a documented correlation structure instead of inventing one arbitrarily.

I used a hidden occupation type variable (outdoor exposure work, indoor service work, unemployed, disabled) that drives two separate things:

- An economic path: occupation type shapes income, which then shapes housing, food, transportation, education, and healthcare access, since CDC's Healthy People 2030 framework groups these together under one Economic Stability domain.
- A completely separate exposure path: occupation type also shapes environment risk directly, since OSHA and CDPH both confirm that outdoor, soil disturbing jobs carry real Valley Fever exposure risk regardless of income.

I kept those two paths independent on purpose, since a construction worker and an indoor customer service worker can earn the same income while having very different exposure risk. I left the symptom variables completely independent of SDoH, since connecting them would mean inventing a correlation strength I have no real source for, and I'd rather be upfront about that gap than fake precision I don't have.

### A real problem I found while checking my own results

When I ran K-means on all 20 standardized variables, I noticed something off in the cluster profile table: one of my symptom variables, fatigue, split perfectly between two clusters (100 percent in one, 0 percent in the other), even though I built fatigue to be completely random and unrelated to anything else. Meanwhile the actual signal I cared about, the exposure risk difference between outdoor and indoor workers, barely differed between those same two clusters.

What I think happened is that K-means treats every standardized variable as equally important, so a random variable that happens to split evenly by chance can look just as useful to the algorithm as real signal, especially once the strongest real signal had already been used up forming the first cluster. I built an automated check into the pipeline that scans every symptom column for this kind of near perfect split, so it catches this class of problem on every run, not just the one time I happened to notice it by eye.

### The PCA fix, and where I initially got the details wrong

To fix the noise problem, I applied PCA before clustering. I checked the loadings to make sure this wasn't just a lucky number: the first component turned out to load almost entirely on my real economic variables (income, healthcare access, food, transportation, housing, education), while the noisy symptom variables spread out thinly across many smaller components. My silhouette score went from 0.062 (raw 20 dimensions) to 0.368 (2 components), and the fake fatigue split disappeared.

I initially settled on keeping 2 components because I'd only compared 2 against 4. When I went back and actually swept every value from 1 through 10 components, I found that 1 component alone gives an even better silhouette (0.573) and better stability under resampling (0.937 versus 0.736 for 2 components), with no noise contamination either way. I'm stating this plainly rather than quietly keeping my earlier, less rigorous answer: the honest conclusion is that 1 component performed best on every metric I checked, and I only kept a second component in places where I wanted a 2D picture for a visualization, not because it was the better performing choice.

### Testing whether PCA would actually preserve a real symptom-SDoH pattern, if one existed

Before trusting that PCA was correctly identifying noise and not accidentally discarding something real, I ran a direct test: I built a version of the data where high environment risk actually causes elevated cough and shortness of breath (a realistic link I deliberately left out of my real design), then reran PCA on it. The second component completely changed character, loading heavily on environment, shortness of breath, and cough, the exact correlated block I had just injected.

This told me something important: PCA doesn't assume symptoms are noise because they're symptoms, it ranks by real correlated variance wherever that variance actually lives in the data. My real pipeline's symptoms only look like noise to PCA because I built them to genuinely be independent. If a real relationship existed, this same method would find and keep it. The honest limitation this reveals is that on real data, I wouldn't have this luxury of already knowing the ground truth, so I couldn't just assume a low-loading variable is safe to drop without checking further.

### Testing DBSCAN, and being honest that it didn't win

I also tried DBSCAN on the same reduced data, mainly because I liked that it can flag outlier patients instead of forcing everyone into a group, and because it doesn't require me to pick a cluster count in advance. It didn't outperform K-means though: my best DBSCAN silhouette was 0.124 against K-means' 0.368, and the result changed a lot depending on one parameter (eps) that I don't have a principled way to set. My guess is that my data forms a few compact, roughly round clusters (since it comes from a handful of discrete occupation categories), which is exactly what K-means is good at, not the kind of oddly shaped, density separated clusters DBSCAN is built to find. I checked the patients DBSCAN flagged as outliers directly, and they didn't show a clinically distinct profile beyond what small sample noise would explain, so I'm reporting this as a real, properly reasoned negative result.

### Making the pipeline actually work on real data, not just my synthetic data

I wanted this to be more than a script that only works because I control the input perfectly. I built a separate data loading module that validates schema, flags and corrects out of range values, excludes patients who are too sparse to responsibly impute, and mode imputes (not mean imputes, since these are ordinal categories, not continuous measurements) any remaining gaps, with every decision written to an audit report rather than hidden. I proved this works, not just assumed it, by deliberately building a messy fake dataset with missing values, invalid entries, and nearly-empty patient records, and running the full pipeline against it end to end with no crashes. The same code now accepts a real CSV directly through a command line flag with no changes required, as long as the real data uses the same 20 column schema.

### Why I don't think my specific PCA conclusion would win on real data, and what I'd use instead

I asked myself directly whether this exact approach would hold up if the lab ran their own real EHR data through it. The honest answer is no, not as is. My PCA fix only worked because I knew, by construction, that my synthetic symptoms were pure noise. Real symptoms are presumably part of the actual signal this research is trying to find, since combining symptom and SDoH data is the lab's whole stated goal. Applying the same "keep the top component and discard the rest" logic on real data risks throwing away exactly the information they care about.

I looked into what the actual published research on clustering real SDoH data uses, and it converges strongly on Latent Class Analysis (LCA), not K-means. Multiple peer reviewed studies apply LCA to real EHR collected SDoH data (using instruments like PRAPARE) specifically because SDoH factors have documented collinearity, and LCA handles that natively as a probabilistic model over categorical responses, without requiring you to already know which variables are safe to compress away. It also selects the number of groups using BIC, a real statistical criterion, rather than an elbow heuristic, and produces soft, probabilistic class membership instead of forcing every patient into exactly one hard boundary.

I built and tested an LCA implementation (using the stepmix package) on my own data to see how it actually performs, not just cite it as a nice idea:

- BIC selected 2 classes as the best fit (lower BIC is better; it increased steadily from 2 through 6 classes in my data).
- The automated noise diagnostic found zero near perfect symptom splits, meaning LCA avoided the noise chasing problem entirely, on the raw 20 dimensional data directly, with no PCA step needed at all.
- The two classes it found line up with an economic risk split similar to what K-means found (one class averaging 1.88 on income and elevated across housing, food, healthcare access; the other averaging 0.46 on income and lower across the same variables).
- Comparing LCA against my K-means results directly (Adjusted Rand Index) showed moderate agreement (0.56 against raw K-means, 0.49 against PCA plus K-means), meaning two structurally very different methods substantially agree on the same underlying grouping, which is itself evidence this economic split is a real pattern, not an artifact of one particular algorithm.
- Like my other methods, LCA also concentrated on the economic branch rather than the exposure branch, so this isn't a case of one method finding everything the others missed, it's consistent confirmation of the same partial picture across four different techniques.

## How I Validated My Clusters

I didn't want to rely on just one number, so I checked quality from a few different angles:

**Silhouette score:** measured how much closer each patient sits to its own cluster compared to the next nearest one. I used Euclidean distance for my standardized K-means result and Gower distance for the K-Modes baseline, since Gower actually makes sense for unordered categorical data.

**Stability check:** resampled 90 percent of my patients twice with different random seeds, refit the clustering both times, and measured how much the overlapping patients agreed on their group assignment (Adjusted Rand Index). This tells me whether my groups are a real, repeatable pattern or just an artifact of one particular sample.

**Cross-algorithm agreement:** compared K-means against K-Modes, and separately against LCA, using the same Adjusted Rand Index, to see how much my result depends on the specific method used, not just whether it's reproducible under resampling.

**Noise diagnostic (self-built):** scanned every symptom column for any near perfect split against the cluster or class labels of every method I tested. This is exactly what caught the fatigue problem in raw K-means, and confirmed its absence in the PCA fixed version and in LCA.

**BIC (for LCA specifically):** a real statistical model-selection criterion, an alternative to the elbow method that doesn't rely on visually judging a curve's bend.

I used the elbow method on K-means' inertia only to pick the number of clusters, since inertia always drops as you add more clusters and doesn't actually tell you whether the clusters are good, just where adding more stops helping much.

I also want to be upfront that I couldn't validate any of this against real outcome data, since I don't have confirmed VF diagnoses attached to synthetic patients. The real SDoH phenotyping literature does exactly this once real data is available, linking phenotype membership to actual health outcomes using prevalence ratios, which would be the natural next step if this were ever run on real EHR data.

## How to Run

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

python3 main.py                          # synthetic data, full comparison pipeline
python3 main.py --input real_data.csv    # same pipeline, run on real data instead
```

The random seed is fixed (42), so results are exactly reproducible, verified independently across two separate machines during development.

## References

- Pu, J., Donovan, F. M., Ellingson, K., Leroy, G., Stone, J., Bedrick, E., & Galgiani, J. N. (2020). Clinician Practice Patterns that Result in the Diagnosis of Coccidioidomycosis Before or During Hospitalization. *Clinical Infectious Diseases*, 73(7), E1587 to E1593. https://doi.org/10.1093/cid/ciaa739
- Zoha, A., Potla, M., Leroy, G., Donovan, F., Kandala, S. S., Wei, F., & Jin, X. Overcoming Annotation and Privacy Bottlenecks: LLM Labeled Synthetic Data for Augmenting Valley Fever Symptom Extraction. Poster presented at the AI Health Innovation Symposium, University of Arizona, February 25, 2026.
- CDC, Healthy People 2030. Social Determinants of Health, Economic Stability domain.
- OSHA and California Department of Public Health guidance on occupational exposure to Coccidioides and recommended controls to prevent take home exposure.
- Huang, Z. (1997, 1998). Clustering large data sets with mixed numeric and categorical values / Extensions to the k-means algorithm for clustering large data sets with categorical values.
- Studies applying Latent Class Analysis to real EHR-collected SDoH data (e.g. using the PRAPARE screening instrument), comparing LCA against factor analysis and hierarchical clustering for SDoH phenotyping, and linking phenotype membership to cardiometabolic and other health outcomes via prevalence ratios.
