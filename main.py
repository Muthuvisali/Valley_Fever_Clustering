"""
main.py

End-to-end pipeline (schema matches this research group's own real
symptom + SDoH extraction pipeline):

  1. Generate synthetic patient data (10 binary symptoms, 10 ordinal
     0/1/2 SDoH risk scores)
  2. Preprocess for K-means (primary, standardized numeric) and K-Modes
     (baseline, nominal categorical)
  3. Select k via elbow method on K-means inertia
  4. Fit final K-means model at chosen k
  5. Evaluate: Euclidean silhouette, stability under resampling
  6. Compare to K-Modes baseline at the same k (demonstrates what
     ignoring ordinal structure costs)
  7. Produce cluster profile summary + visualizations
  8. Save everything to outputs/
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from data_generator import generate_synthetic_patients, SYMPTOM_COLS, SDOH_COLS
from preprocessing import prepare_for_kmeans_primary, prepare_for_kmodes_baseline, ALL_FEATURE_COLS
from clustering import run_kmeans_for_k_range, run_kmodes_for_k_range, select_k_by_elbow
from evaluation import euclidean_silhouette, gower_silhouette_nominal, stability_check_kmeans

sns.set_theme(style="whitegrid")
OUT = "outputs"


def main():
    print("=" * 70)
    print("VALLEY FEVER PATIENT GROUPING - K-MEANS (ORDINAL) PIPELINE")
    print("=" * 70)

    # 1. Generate data
    df = generate_synthetic_patients(n_patients=800)
    df.to_csv(f"{OUT}/synthetic_patients.csv", index=False)
    print(f"\n[1/7] Generated {len(df)} synthetic patients "
          f"({len(SYMPTOM_COLS)} binary symptoms + {len(SDOH_COLS)} ordinal SDoH).")

    # 2. Preprocess
    scaled_df = prepare_for_kmeans_primary(df)
    nominal_df = prepare_for_kmodes_baseline(df)
    print("[2/7] Preprocessed: standardized numeric (K-means) + nominal cast (K-Modes baseline).")

    # 3. K selection via elbow (K-means inertia)
    k_range = range(2, 8)
    kmeans_results = run_kmeans_for_k_range(scaled_df, k_range)
    inertias = {k: kmeans_results[k]["inertia"] for k in k_range}
    chosen_k = select_k_by_elbow(inertias)
    print(f"[3/7] K-means inertia by k: {inertias}")
    print(f"       Elbow-selected k = {chosen_k}")

    plt.figure(figsize=(7, 5))
    plt.plot(list(inertias.keys()), list(inertias.values()), marker="o")
    plt.axvline(chosen_k, color="red", linestyle="--", label=f"selected k={chosen_k}")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("K-means inertia")
    plt.title("Elbow method: K-means inertia vs k (standardized ordinal data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/elbow_plot.png", dpi=150)
    plt.close()

    # 4. Final K-means model at chosen k
    final_labels = kmeans_results[chosen_k]["labels"]
    df["cluster_kmeans"] = final_labels
    print(f"[4/7] Fitted final K-means model with k={chosen_k}.")
    print(f"       Cluster sizes: {pd.Series(final_labels).value_counts().sort_index().to_dict()}")

    # 5. Evaluation: Euclidean silhouette + stability
    sil_score = euclidean_silhouette(scaled_df, final_labels)
    print(f"[5/7] Euclidean silhouette score (K-means, ordinal-respecting): {sil_score:.4f}")

    ari_stability, n_common = stability_check_kmeans(df, ALL_FEATURE_COLS, k=chosen_k)
    print(f"       Stability check (ARI across 90% resamples, n={n_common} common patients): {ari_stability:.4f}")

    # 6. Baseline comparison: K-Modes on nominal-cast data, same k
    kmodes_results = run_kmodes_for_k_range(nominal_df, range(chosen_k, chosen_k + 1))
    kmodes_labels = kmodes_results[chosen_k]["labels"]
    kmodes_sil = gower_silhouette_nominal(nominal_df, kmodes_labels)
    agreement_with_kmodes = adjusted_rand_score(final_labels, kmodes_labels)
    print(f"[6/7] Baseline K-Modes (nominal, order discarded) Gower silhouette: {kmodes_sil:.4f}")
    print(f"       Agreement between K-means (ordinal) and K-Modes (nominal) (ARI): {agreement_with_kmodes:.4f}")

    # 7. Cluster profile summary (qualitative interpretation)
    profile = df.groupby("cluster_kmeans")[ALL_FEATURE_COLS].mean().round(2)
    profile.to_csv(f"{OUT}/cluster_profiles.csv")
    print(f"\n[7/7] Cluster profile summary (mean value per variable per cluster):")
    print(profile.to_string())

    # Visualization: 2D PCA projection colored by K-means cluster
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled_df.to_numpy())
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=final_labels, cmap="tab10", s=15, alpha=0.7)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    plt.title(f"K-means clusters (k={chosen_k}), PCA projection for visualization only")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(f"{OUT}/cluster_pca_projection.png", dpi=150)
    plt.close()

    # Save all evaluation numbers together
    summary = {
        "n_patients": len(df),
        "schema": {
            "symptom_cols_binary": SYMPTOM_COLS,
            "sdoh_cols_ordinal_0_1_2": SDOH_COLS,
        },
        "chosen_k": int(chosen_k),
        "kmeans_inertia_by_k": {str(k): float(v) for k, v in inertias.items()},
        "kmeans_euclidean_silhouette": float(sil_score),
        "kmeans_stability_ari_90pct_resample": float(ari_stability),
        "kmodes_baseline_gower_silhouette": float(kmodes_sil),
        "kmeans_vs_kmodes_ari": float(agreement_with_kmodes),
        "note": (
            "Synthetic data uses independently random values with no built-in "
            "correlation structure. Evaluation scores here validate that the "
            "PIPELINE works correctly, not that the clusters represent real "
            "clinical patterns. Schema mirrors this research group's own "
            "symptom + SDoH extraction scheme (10 binary symptoms, 10 ordinal "
            "0/1/2 SDoH risk scores). See README for full discussion."
        ),
    }
    with open(f"{OUT}/evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    df.to_csv(f"{OUT}/patients_with_clusters.csv", index=False)

    print("\n" + "=" * 70)
    print("DONE. All outputs saved to outputs/")
    print("=" * 70)


if __name__ == "__main__":
    main()
