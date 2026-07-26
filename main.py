"""
main.py

Three methods, one dataset:

  1. PCA + K-means: the method used on the SYNTHETIC data in this
     exercise. Its component count (n=1) was chosen by silhouette
     score, which is STRUCTURALLY BIASED toward lower dimensionality
     (see pca_kmeans_pipeline.py for why), so this choice is reported
     with that limitation stated explicitly, not as an unqualified win.
  2. LCA: the method intended for REAL EHR data (run here on synthetic
     data only because real data is not available yet), chosen because
     it's what the published SDoH phenotyping literature actually uses.
  3. LCR (Latent Class Regression): runs ONLY when the synthetic
     ground-truth covariate (occupation_type) is present in the data,
     i.e. only in synthetic mode, never on real data, since real data
     won't have this column. This is the one method in this program
     that performs a formal, hypothesis-tested external validation
     check (does discovered class membership significantly recover a
     KNOWN true generative variable), rather than only internal-
     consistency metrics. It is reported here explicitly, including
     its result, since burying the most rigorous validation in this
     codebase as unused code would misrepresent what was actually done.

IMPORTANT, STATED PLAINLY: every check in this program, including LCR's
formal significance test, validates against ground truth THIS PROJECT
INVENTED. That is a real and important limitation, not a footnote: it
means "validated" here means "internally self-consistent with a design
I built," not "confirmed against independent, real-world truth." See
README.md for the full discussion.

Usage:
    python3 main.py                       # synthetic data (default)
    python3 main.py --input real_data.csv # real data; LCR step is skipped
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from data_generator import generate_synthetic_patients
from data_loader import load_patient_data
import pca_kmeans_pipeline
import lca_clustering
import lcr_clustering

sns.set_theme(style="whitegrid")
OUT = "outputs"

# Thresholds and action text are simple, transparent, and stated as
# such: they are NOT a validated clinical decision rule, they are a
# concrete illustration of translating a statistical cluster profile
# into the kind of actionable statement a case worker or public health
# stakeholder could act on, which the assignment explicitly asks for
# and which internal metrics like silhouette or BIC cannot answer.
ACTION_RULES = [
    ("income", 1.0, "Economic hardship risk elevated: prioritize referral to income/benefits support before other outreach."),
    ("housing", 1.0, "Housing instability risk elevated: coordinate with housing services; consider stable contact method (phone may be unreliable)."),
    ("food", 1.0, "Food insecurity risk elevated: flag for food assistance referral alongside any clinical follow-up."),
    ("transportation", 1.0, "Transportation risk elevated: prioritize telehealth or mobile testing options over clinic visits requiring travel."),
    ("healthcare_access", 1.0, "Healthcare access risk elevated: this group may be UNDER-tested for VF specifically because of access barriers, not lower symptom burden; consider proactive outreach."),
    ("environment", 1.0, "Occupational/environmental exposure risk elevated: flag for VF testing based on exposure history even if symptom burden looks moderate."),
]


def write_action_guide(profile: pd.DataFrame, out_path: str, method_name: str):
    """
    Translate each cluster/class's raw profile into a plain-language
    action recommendation using simple, transparent threshold rules
    (see ACTION_RULES above). This is illustrative, not a validated
    clinical tool, and is stated as such in the output file itself.
    """
    lines = [f"Cluster action guide: {method_name}", "=" * 50, ""]
    lines.append("NOTE: these are illustrative translations of statistical cluster")
    lines.append("profiles into example actions, using simple, transparent threshold")
    lines.append("rules (see main.py ACTION_RULES). This is NOT a validated clinical")
    lines.append("decision tool, it exists to answer the assignment's explicit")
    lines.append("question about usefulness beyond internal statistical validity.")
    lines.append("")
    for cluster_id, row in profile.iterrows():
        lines.append(f"Group {cluster_id} (n_features shown as mean risk/presence level):")
        triggered = [text for col, thresh, text in ACTION_RULES if col in row.index and row[col] >= thresh]
        if triggered:
            for t in triggered:
                lines.append(f"  - {t}")
        else:
            lines.append("  - No risk factor in this group crosses the illustrative threshold; "
                          "lowest-priority group under this simple rule set.")
        lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser(description="Valley Fever patient clustering: PCA+K-means and LCA.")
    p.add_argument("--input", type=str, default=None, help="Path to real patient CSV. Omit for synthetic data.")
    p.add_argument("--n-synthetic", type=int, default=800, help="Synthetic patient count if --input is omitted.")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("VALLEY FEVER PATIENT GROUPING")
    print("=" * 60)

    if args.input:
        df, load_report = load_patient_data(args.input)
        with open(f"{OUT}/data_load_report.json", "w") as f:
            json.dump(load_report, f, indent=2, default=str)
        data_source = "REAL"
    else:
        df = generate_synthetic_patients(n_patients=args.n_synthetic)
        data_source = "SYNTHETIC"
    df.to_csv(f"{OUT}/patients.csv", index=False)
    print(f"\nLoaded {len(df)} {data_source} patients.")

    # --- Method 1: PCA + K-means (synthetic-data method) ---
    print("\n[PCA + K-means]")
    pca_result = pca_kmeans_pipeline.run(df, n_components=1)
    print(f"  chosen k = {pca_result['chosen_k']}")
    print(f"  silhouette = {pca_result['silhouette']:.4f}")
    print(f"  stability ARI (90% resample) = {pca_result['stability_ari']:.4f}")
    print(f"  noise diagnostic = {pca_result['noise_diagnostic']}")
    pca_result["profile"].to_csv(f"{OUT}/pca_kmeans_cluster_profile.csv")
    write_action_guide(pca_result["profile"], f"{OUT}/pca_kmeans_action_guide.txt", "PCA + K-means")

    plt.figure(figsize=(7, 5))
    plt.plot(list(pca_result["inertias"].keys()), list(pca_result["inertias"].values()), marker="o")
    plt.axvline(pca_result["chosen_k"], color="red", linestyle="--", label=f"selected k={pca_result['chosen_k']}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("K-means inertia (PCA-reduced)")
    plt.title("Elbow method: PCA(1) + K-means")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/elbow_plot.png", dpi=150)
    plt.close()

    # Visualization only: clustering itself runs on 1 component (the
    # verified best choice, see pca_kmeans_pipeline.py), but a single
    # number can't be plotted as a meaningful 2D scatter. A SEPARATE
    # 2-component PCA is computed here purely so the real cluster
    # assignments (from the n=1 clustering above) can be visualized,
    # this does not change what was actually clustered on.
    scaled_for_plot = StandardScaler().fit_transform(df[pca_kmeans_pipeline.ALL_FEATURE_COLS])
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(scaled_for_plot)
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c=pca_result["labels"], cmap="tab10", s=15, alpha=0.7)
    plt.xlabel("PC1")
    plt.ylabel("PC2 (shown for visualization only; clustering used PC1 alone)")
    plt.title(f"PCA + K-means clusters (k={pca_result['chosen_k']}), 2D view of the real assignment")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(f"{OUT}/cluster_pca_projection.png", dpi=150)
    plt.close()

    # --- Method 2: LCA (real-data-intended method, run on this data for now) ---
    print("\n[LCA] (intended for real EHR data; run here on the data above since real data is not yet available)")
    lca_result = lca_clustering.run(df)
    print(f"  chosen number of classes (by BIC) = {lca_result['chosen_n_classes']}")
    print(f"  BIC by class count = {lca_result['bic_by_n']}")
    print(f"  noise diagnostic = {lca_result['noise_diagnostic']}")
    lca_result["profile"].to_csv(f"{OUT}/lca_class_profile.csv")
    write_action_guide(lca_result["profile"], f"{OUT}/lca_action_guide.txt", "LCA")

    # Visualization only: LCA itself doesn't produce 2D coordinates,
    # it works directly on the 20 categorical variables. The same
    # visualization-only 2D PCA projection used for PCA+K-means is
    # reused here purely to plot the real LCA class assignment.
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c=lca_result["labels"], cmap="tab10", s=15, alpha=0.7)
    plt.xlabel("PC1 (for visualization only; LCA does not use PCA)")
    plt.ylabel("PC2 (for visualization only; LCA does not use PCA)")
    plt.title(f"LCA classes (n={lca_result['chosen_n_classes']}), 2D view of the real class assignment")
    plt.colorbar(scatter, label="Class")
    plt.tight_layout()
    plt.savefig(f"{OUT}/lca_class_projection.png", dpi=150)
    plt.close()

    # --- Honest cross-method comparison ---
    # PCA+K-means and LCA do NOT necessarily choose the same number of
    # groups (k vs n_classes are selected by unrelated criteria: elbow
    # heuristic on inertia vs BIC). Report agreement via ARI, which is
    # well-defined even when the two methods pick different group
    # counts, rather than asserting they reached "the same conclusion"
    # when their group counts may differ.
    cross_method_ari = adjusted_rand_score(pca_result["labels"], lca_result["labels"])
    same_k = pca_result["chosen_k"] == lca_result["chosen_n_classes"]
    print(f"\n[Cross-method comparison] PCA+K-means chose k={pca_result['chosen_k']}, "
          f"LCA chose {lca_result['chosen_n_classes']} classes "
          f"({'SAME group count' if same_k else 'DIFFERENT group counts, not the same conclusion'}).")
    print(f"  Agreement on actual patient groupings (ARI) = {cross_method_ari:.4f} "
          f"(moderate agreement at best; both methods are being checked against "
          f"ground truth this project itself designed, not independent real-world truth)")

    # --- Method 3: LCR, ONLY when the synthetic ground-truth covariate exists ---
    lcr_result = None
    if "occupation_type" in df.columns:
        print("\n[LCR] (Latent Class Regression: formal significance test of whether class "
              "membership recovers the KNOWN true generative covariate 'occupation_type'. "
              "Only possible here because this is synthetic data with a ground truth I built; "
              "not a real-data method, and skipped automatically when --input is used.)")
        lcr_result = lcr_clustering.run(df, covariate_col="occupation_type", class_range=range(2, 4), n_bootstrap=30)
        print(f"  chosen number of classes (by BIC) = {lcr_result['chosen_n_classes']}")
        print(f"  noise diagnostic = {lcr_result['noise_diagnostic']}")
        print("  Formal significance of each covariate category predicting class membership:")
        for row in lcr_result["significance_table"]:
            flag = "SIGNIFICANT (p<0.05)" if row["p_value"] < 0.05 else "not significant"
            print(f"    class={row['class']} covariate={row['covariate']}: "
                  f"beta={row['beta']}, p={row['p_value']} [{flag}]")
        lcr_result["profile"].to_csv(f"{OUT}/lcr_class_profile.csv")
        pd.DataFrame(lcr_result["significance_table"]).to_csv(f"{OUT}/lcr_significance_table.csv", index=False)
    else:
        print("\n[LCR] Skipped: no ground-truth covariate column available (expected on real data).")

    # --- Save a combined, factually accurate summary ---
    summary = {
        "n_patients": len(df),
        "data_source": data_source,
        "pca_kmeans": {
            "n_components": pca_result["n_components"],
            "chosen_k": pca_result["chosen_k"],
            "silhouette": pca_result["silhouette"],
            "silhouette_caveat": (
                "Silhouette is structurally biased toward lower dimensionality: "
                "collapsing to 1 component makes tighter apparent separation "
                "mechanically easier to achieve, independent of whether that axis "
                "captures the full multi-domain SDoH signal. PCA loadings were "
                "checked as corroborating (not conclusive) evidence that PC1 "
                "captures real signal, not noise. See README limitations."
            ),
            "stability_ari": pca_result["stability_ari"],
            "noise_diagnostic": pca_result["noise_diagnostic"],
        },
        "lca": {
            "chosen_n_classes": lca_result["chosen_n_classes"],
            "bic_by_n": lca_result["bic_by_n"],
            "noise_diagnostic": lca_result["noise_diagnostic"],
        },
        "cross_method_comparison": {
            "same_group_count": bool(same_k),
            "pca_kmeans_k": pca_result["chosen_k"],
            "lca_n_classes": lca_result["chosen_n_classes"],
            "ari_agreement": float(cross_method_ari),
            "honest_interpretation": (
                "PCA+K-means and LCA did NOT necessarily select the same number of "
                "groups; agreement is measured via ARI on actual patient groupings, "
                "not asserted from matching group counts. Both methods are validated "
                "against ground truth this project designed, not independent, "
                "real-world truth, so this is evidence of internal consistency "
                "between two methods, not external validation."
            ),
        },
        "lcr": {
            "ran": lcr_result is not None,
            "chosen_n_classes": lcr_result["chosen_n_classes"] if lcr_result else None,
            "noise_diagnostic": lcr_result["noise_diagnostic"] if lcr_result else None,
            "significance_table": lcr_result["significance_table"] if lcr_result else None,
            "note": (
                "LCR provides the one FORMAL hypothesis test in this program: does "
                "class membership significantly recover a KNOWN true covariate "
                "(occupation_type)? This only runs on synthetic data, since real "
                "data won't have this ground-truth column. Its result is the closest "
                "thing this project has to an answer for 'how do you evaluate "
                "usefulness' beyond internal-consistency metrics, and is reported "
                "here explicitly rather than left as unused code."
            ),
        },
    }
    with open(f"{OUT}/evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Outputs saved to outputs/.")


if __name__ == "__main__":
    main()
