import json
import numpy as np
import pandas as pd
import hdbscan

from pathlib import Path
from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
)

UMAP_PATH = BASE_DIR / "umap_reduced.npy"
CSV_PATH = BASE_DIR / "clustered_embeddings.csv"

OUTPUT_DIR = BASE_DIR / "parameter_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# EXPERIMENT CONFIGURATIONS
# --------------------------------------------------

EXPERIMENTS = [
    {"name": "baseline", "min_cluster_size": 100, "min_samples": 5},
    {"name": "A", "min_cluster_size": 50, "min_samples": 5},
    {"name": "B", "min_cluster_size": 150, "min_samples": 5},
    {"name": "C", "min_cluster_size": 100, "min_samples": 10},
    {"name": "D", "min_cluster_size": 100, "min_samples": 15},
]

# --------------------------------------------------
# LOAD EXISTING DATA
# --------------------------------------------------

print("\nLoading existing UMAP embeddings and metadata...")

X = np.load(UMAP_PATH)
df = pd.read_csv(CSV_PATH)

if len(X) != len(df):
    raise ValueError(
        f"Row mismatch: UMAP has {len(X)} rows, "
        f"CSV has {len(df)} rows."
    )

if df["category"].isna().any():
    raise ValueError("Missing category labels found in metadata.")

y_true = df["category"].astype(str).to_numpy()

print(f"Images: {len(X):,}")
print(f"UMAP dimensions: {X.shape[1]}")

# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    return {
        "homogeneity": homogeneity_score(y_true, y_pred),
        "completeness": completeness_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "ARI": adjusted_rand_score(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
    }

# --------------------------------------------------
# RUN EXPERIMENTS
# --------------------------------------------------

all_results = []

for exp in EXPERIMENTS:

    name = exp["name"]
    min_cluster_size = exp["min_cluster_size"]
    min_samples = exp["min_samples"]

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {name}")
    print(f"min_cluster_size: {min_cluster_size}")
    print(f"min_samples: {min_samples}")
    print("=" * 60)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    labels = clusterer.fit_predict(X)

    # Cluster statistics
    noise_mask = labels == -1
    non_noise_mask = ~noise_mask

    noise_count = int(noise_mask.sum())
    noise_percentage = noise_count / len(labels) * 100

    number_of_clusters = len(set(labels) - {-1})

    # Evaluation including noise
    metrics_all = calculate_metrics(y_true, labels)

    # Evaluation excluding noise
    if non_noise_mask.sum() > 0:
        metrics_no_noise = calculate_metrics(
            y_true[non_noise_mask],
            labels[non_noise_mask],
        )
    else:
        metrics_no_noise = {}

    # Collect results
    result = {
        "experiment": name,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "images": len(labels),
        "clusters": number_of_clusters,
        "noise_count": noise_count,
        "noise_percentage": noise_percentage,
    }

    for metric, value in metrics_all.items():
        result[f"{metric}_all"] = value

    for metric, value in metrics_no_noise.items():
        result[f"{metric}_no_noise"] = value

    all_results.append(result)

    # Save individual cluster labels
    np.save(
        OUTPUT_DIR / f"labels_{name}.npy",
        labels
    )

    # Save cluster sizes
    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .rename_axis("cluster")
        .reset_index(name="image_count")
    )

    cluster_sizes.to_csv(
        OUTPUT_DIR / f"cluster_sizes_{name}.csv",
        index=False
    )

    print(f"Clusters: {number_of_clusters}")
    print(f"Noise: {noise_count} ({noise_percentage:.2f}%)")

    print("\nMetrics including noise:")
    for metric, value in metrics_all.items():
        print(f"{metric}: {value:.4f}")

    print("\nMetrics excluding noise:")
    for metric, value in metrics_no_noise.items():
        print(f"{metric}: {value:.4f}")

# --------------------------------------------------
# SAVE COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_path = OUTPUT_DIR / "comparison_summary.csv"

results_df.to_csv(results_path, index=False)

# Save experiment configurations
with open(OUTPUT_DIR / "experiment_config.json", "w") as f:
    json.dump(EXPERIMENTS, f, indent=4)

# --------------------------------------------------
# DISPLAY COMPARISON TABLE
# --------------------------------------------------

print("\n\n" + "=" * 90)
print("HDBSCAN PARAMETER COMPARISON")
print("=" * 90)

display_columns = [
    "experiment",
    "min_cluster_size",
    "min_samples",
    "clusters",
    "noise_percentage",
    "homogeneity_all",
    "completeness_all",
    "v_measure_all",
    "ARI_all",
    "NMI_all",
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nFull comparison saved to:")
print(results_path)

print("\nIndividual cluster labels and sizes saved to:")
print(OUTPUT_DIR)

print("\n" + "=" * 90)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 90)

