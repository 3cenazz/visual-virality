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

CSV_PATH = CLUSTERING_DIR / "final_visual_taxonomy.csv"
EMBEDDINGS_PATH = CLUSTERING_DIR / "umap_reduced.npy"

df = pd.read_csv(CSV_PATH)
embeddings = np.load(EMBEDDINGS_PATH)

if len(df) != len(embeddings):
    raise ValueError("CSV and embedding counts do not match.")

def evaluate(name, X, labels):
    n_samples = len(X)
    n_clusters = len(np.unique(labels))

    print(f"\n========== {name} ==========")
    print(f"Images evaluated: {n_samples}")
    print(f"Clusters: {n_clusters}")
    print(f"Coverage: {n_samples / len(df) * 100:.2f}%")

    if n_clusters < 2 or n_samples <= n_clusters:
        print("Not enough clusters for internal metrics.")
        return

    sample_size = min(5000, n_samples)

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=sample_size,
        random_state=42,
    )

    dbi = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)

    print(f"Silhouette score: {silhouette:.4f}")
    print(f"Davies-Bouldin index: {dbi:.4f}")
    print(f"Calinski-Harabasz index: {ch:.2f}")
    print(f"Silhouette sample size: {sample_size}")

# 1. Original clustering
original_labels = df["original_cluster"].to_numpy()
original_mask = original_labels != -1

evaluate(
    "ORIGINAL HDBSCAN CLUSTERING",
    embeddings[original_mask],
    original_labels[original_mask],
)

# 2. Final detailed taxonomy
final_mask = ~df["visual_category"].str.startswith(
    "Unassigned"
).to_numpy()

final_embeddings = embeddings[final_mask]

final_labels, _ = pd.factorize(
    df.loc[final_mask, "visual_category"]
)

evaluate(
    "FINAL DETAILED TAXONOMY",
    final_embeddings,
    final_labels,
)

# 3. Coverage summary
coverage = pd.DataFrame([
    {
        "level": "Original clustering",
        "total_images": len(df),
        "assigned_images": int(original_mask.sum()),
        "unassigned_images": int((~original_mask).sum()),
        "coverage_percentage": original_mask.mean() * 100,
    },
    {
        "level": "Final detailed taxonomy",
        "total_images": len(df),
        "assigned_images": int(final_mask.sum()),
        "unassigned_images": int((~final_mask).sum()),
        "coverage_percentage": final_mask.mean() * 100,
    },
])

coverage.to_csv(
    CLUSTERING_DIR / "taxonomy_coverage.csv",
    index=False,
)

print("\n========== EVALUATION COMPLETE ==========")
print(coverage.to_string(index=False))
