"""
main.py

Small program, two methods, one dataset:

  1. PCA + K-means: the method for the SYNTHETIC data used in this
     exercise, since it was validated against a known noise structure
     we built ourselves.
  2. LCA: the method intended for REAL EHR data (run here on synthetic
     data only because real data is not available yet), chosen because
     it's what the published SDoH phenotyping literature actually uses,
     and because it doesn't require assuming in advance which variables
     are safe to treat as noise, an assumption PCA's fix depended on.

Usage:
    python3 main.py                       # synthetic data (default)
    python3 main.py --input real_data.csv # real data, same two methods
"""

import argparse
import json
import matplotlib.pyplot as plt
import seaborn as sns

from data_generator import generate_synthetic_patients
from data_loader import load_patient_data
import pca_kmeans_pipeline
import lca_clustering

sns.set_theme(style="whitegrid")
OUT = "outputs"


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

    # --- Method 2: LCA (real-data-intended method, run on this data for now) ---
    print("\n[LCA] (intended for real EHR data; run here on the data above since real data is not yet available)")
    lca_result = lca_clustering.run(df)
    print(f"  chosen number of classes (by BIC) = {lca_result['chosen_n_classes']}")
    print(f"  BIC by class count = {lca_result['bic_by_n']}")
    print(f"  noise diagnostic = {lca_result['noise_diagnostic']}")
    lca_result["profile"].to_csv(f"{OUT}/lca_class_profile.csv")

    # --- Save a combined summary ---
    summary = {
        "n_patients": len(df),
        "data_source": data_source,
        "pca_kmeans": {
            "n_components": pca_result["n_components"],
            "chosen_k": pca_result["chosen_k"],
            "silhouette": pca_result["silhouette"],
            "stability_ari": pca_result["stability_ari"],
            "noise_diagnostic": pca_result["noise_diagnostic"],
        },
        "lca": {
            "chosen_n_classes": lca_result["chosen_n_classes"],
            "bic_by_n": lca_result["bic_by_n"],
            "noise_diagnostic": lca_result["noise_diagnostic"],
        },
    }
    with open(f"{OUT}/evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Outputs saved to outputs/.")


if __name__ == "__main__":
    main()
