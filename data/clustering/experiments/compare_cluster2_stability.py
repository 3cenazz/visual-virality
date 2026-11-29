from pathlib import Path
import itertools
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
    / "cluster_2_subclustering"
)

EXPERIMENTS = [
    "mcs_10_ms_3",
    "mcs_15_ms_3",
    "mcs_20_ms_3",
    "mcs_15_ms_5",
    "mcs_25_ms_5",
]

def load_clusters(experiment):
    path = BASE_DIR / experiment / "subclustered_images.csv"
    df = pd.read_csv(path)

    return {
        int(cluster): set(group["crop_filename"].dropna())
        for cluster, group in df.groupby("subcluster")
    }

def compare_clusters(clusters_a, clusters_b):
    results = []

    for label_a, images_a in clusters_a.items():
        if label_a == -1:
            continue

        for label_b, images_b in clusters_b.items():
            if label_b == -1:
                continue

            intersection = images_a & images_b
            union = images_a | images_b

            if not intersection:
                continue

            results.append({
                "cluster_a": label_a,
                "cluster_b": label_b,
                "shared_images": len(intersection),
                "size_a": len(images_a),
                "size_b": len(images_b),
                "jaccard": len(intersection) / len(union),
                "precision_a": len(intersection) / len(images_a),
                "recall_b": len(intersection) / len(images_b),
            })

    return sorted(
        results,
        key=lambda x: x["jaccard"],
        reverse=True
    )

all_clusters = {
    exp: load_clusters(exp)
    for exp in EXPERIMENTS
}

rows = []

for exp_a, exp_b in itertools.combinations(EXPERIMENTS, 2):
    matches = compare_clusters(
        all_clusters[exp_a],
        all_clusters[exp_b]
    )

    for match in matches:
        rows.append({
            "experiment_a": exp_a,
            "experiment_b": exp_b,
            **match
        })

        # Print only meaningful overlaps
        if match["jaccard"] >= 0.20:
            print(
                f"\n{exp_a} cluster {match['cluster_a']} "
                f"<-> {exp_b} cluster {match['cluster_b']}"
            )
            print(
                f"Shared: {match['shared_images']} | "
                f"Jaccard: {match['jaccard']:.3f} | "
                f"Precision: {match['precision_a']:.3f} | "
                f"Recall: {match['recall_b']:.3f}"
            )

output = pd.DataFrame(rows)
output_path = BASE_DIR / "cluster2_stability_comparison.csv"
output.to_csv(output_path, index=False)

print("\n====================================")
print("CLUSTER 2 STABILITY COMPARISON DONE")
print("====================================")
print(f"Saved: {output_path}")
