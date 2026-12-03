from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

DATA_ROOT = Path(__file__).resolve().parents[2]

CLUSTERING_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
)

df = pd.read_csv(CLUSTERING_DIR / "final_visual_taxonomy.csv")
X = np.load(CLUSTERING_DIR / "umap_reduced.npy")

if len(df) != len(X):
    raise ValueError("CSV and embedding counts do not match.")

results = []

for parent_cluster in [2, 5]:

    parent_mask = df["original_cluster"] == parent_cluster
    parent_count = int(parent_mask.sum())

    # Exclude secondary-level noise
    assigned_mask = (
        parent_mask
        & df["subcluster"].notna()
        & (df["subcluster"] != -1)
    )

    X_selected = X[assigned_mask]

    labels, unique_subclusters = pd.factorize(
        df.loc[assigned_mask, "subcluster"]
    )

    assigned_count = len(X_selected)
    noise_count = parent_count - assigned_count
    n_clusters = len(unique_subclusters)

    print("\n" + "=" * 55)
    print(f"ORIGINAL CLUSTER {parent_cluster}")
    print("=" * 55)

    print(f"Original images: {parent_count}")
    print(f"Assigned to subclusters: {assigned_count}")
    print(f"Subcluster noise: {noise_count}")
    print(
        f"Subclustering coverage: "
        f"{assigned_count / parent_count * 100:.2f}%"
    )
    print(f"Number of subclusters: {n_clusters}")

    print("\nSubcluster sizes:")
    print(
        df.loc[assigned_mask, "subcluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    if n_clusters < 2:
        print("\nNot enough subclusters for internal metrics.")
        continue

    silhouette = silhouette_score(
        X_selected,
        labels,
        random_state=42,
    )

    dbi = davies_bouldin_score(X_selected, labels)
    ch = calinski_harabasz_score(X_selected, labels)

    print("\nInternal metrics:")
    print(f"Silhouette: {silhouette:.4f}")
    print(f"Davies-Bouldin: {dbi:.4f}")
    print(f"Calinski-Harabasz: {ch:.2f}")

    results.append({
        "original_cluster": parent_cluster,
        "original_images": parent_count,
        "assigned_images": assigned_count,
        "subcluster_noise": noise_count,
        "coverage_percentage": assigned_count / parent_count * 100,
        "number_of_subclusters": n_clusters,
        "silhouette": silhouette,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,
    })

results_df = pd.DataFrame(results)

output_path = CLUSTERING_DIR / "parent_subcluster_metrics.csv"
results_df.to_csv(output_path, index=False)

print("\n" + "=" * 55)
print("EVALUATION COMPLETE")
print("=" * 55)
print(results_df.to_string(index=False))
print(f"\nSaved to: {output_path}")
