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

original_labels = df["original_cluster"].to_numpy()

final_mask = ~df["visual_category"].str.startswith(
    "Unassigned"
).to_numpy()

original_mask = original_labels != -1

# The same 7,167 images for both restricted comparisons
common_mask = final_mask

final_labels, _ = pd.factorize(
    df.loc[final_mask, "visual_category"]
)

def evaluate(name, mask, labels):
    X_selected = X[mask]

    if len(X_selected) != len(labels):
        raise ValueError(f"Label mismatch in {name}")

    n_clusters = len(np.unique(labels))
    sample_size = min(5000, len(X_selected))

    print(f"\n========== {name} ==========")
    print(f"Images: {len(X_selected)}")
    print(f"Clusters: {n_clusters}")
    print(f"Coverage: {len(X_selected) / len(df) * 100:.2f}%")

    print(
        "Silhouette:",
        round(
            silhouette_score(
                X_selected,
                labels,
                sample_size=sample_size,
                random_state=42,
            ), 4
        )
    )

    print(
        "Davies-Bouldin:",
        round(
            davies_bouldin_score(X_selected, labels), 4
        )
    )

    print(
        "Calinski-Harabasz:",
        round(
            calinski_harabasz_score(X_selected, labels), 2
        )
    )

# 1. Original clustering with its original coverage
evaluate(
    "ORIGINAL CLUSTERING - ALL ASSIGNED",
    original_mask,
    original_labels[original_mask],
)

# 2. Original labels, same images as final taxonomy
evaluate(
    "ORIGINAL CLUSTERING - SAME 7167 IMAGES",
    common_mask,
    original_labels[common_mask],
)

# 3. Final detailed taxonomy
evaluate(
    "FINAL DETAILED TAXONOMY - SAME 7167 IMAGES",
    final_mask,
    final_labels,
)

print("\n====================================")
print("FAIR COMPARISON COMPLETE")
print("====================================")
