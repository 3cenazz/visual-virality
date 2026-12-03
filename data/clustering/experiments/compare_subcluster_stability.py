
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = (
    Path(__file__).resolve().parents[2]
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
    / "cluster_5_subclustering"
)

CONFIGS = [
    "mcs_100_ms_5",
    "mcs_100_ms_10",
    "mcs_50_ms_5",
]

# Load image assignments from each experiment
assignments = {}

for config in CONFIGS:

    path = BASE_DIR / config / "subclustered_images.csv"
    df = pd.read_csv(path)

    assignments[config] = (
        df[["crop_filename", "subcluster"]]
        .rename(columns={"subcluster": config})
    )

# Merge assignments using image identity
merged = assignments[CONFIGS[0]]

for config in CONFIGS[1:]:

    merged = merged.merge(
        assignments[config],
        on="crop_filename",
        how="inner",
        validate="one_to_one"
    )

print(f"\nImages compared: {len(merged)}")

# --------------------------------------------------
# Compare two configurations
# --------------------------------------------------

def compare_configs(config_a, config_b):

    print("\n" + "=" * 75)
    print(f"COMPARING {config_a} vs {config_b}")
    print("=" * 75)

    labels_a = merged[config_a].to_numpy()
    labels_b = merged[config_b].to_numpy()

    clusters_a = sorted(set(labels_a) - {-1})
    clusters_b = sorted(set(labels_b) - {-1})

    rows = []

    for cluster_a in clusters_a:

        mask_a = labels_a == cluster_a
        size_a = mask_a.sum()

        for cluster_b in clusters_b:

            mask_b = labels_b == cluster_b
            size_b = mask_b.sum()

            intersection = np.sum(mask_a & mask_b)
            union = np.sum(mask_a | mask_b)

            jaccard = intersection / union if union else 0

            precision = (
                intersection / size_a if size_a else 0
            )

            recall = (
                intersection / size_b if size_b else 0
            )

            rows.append({
                "cluster_a": cluster_a,
                "cluster_b": cluster_b,
                "images_a": size_a,
                "images_b": size_b,
                "shared_images": intersection,
                "jaccard": jaccard,
                "precision": precision,
                "recall": recall,
            })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        ["cluster_a", "jaccard"],
        ascending=[True, False]
    )

    # Display the two strongest matches for each cluster
    print("\nBest matching clusters:")

    for cluster_a in clusters_a:

        matches = result[
            result["cluster_a"] == cluster_a
        ].head(3)

        print(f"\nCluster {cluster_a}:")

        print(
            matches[
                [
                    "cluster_b",
                    "shared_images",
                    "jaccard",
                    "precision",
                    "recall",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}"
            )
        )

    return result


# --------------------------------------------------
# Run pairwise comparisons
# --------------------------------------------------

all_results = []

for i in range(len(CONFIGS)):

    for j in range(i + 1, len(CONFIGS)):

        config_a = CONFIGS[i]
        config_b = CONFIGS[j]

        result = compare_configs(config_a, config_b)

        result["comparison"] = f"{config_a}_vs_{config_b}"

        all_results.append(result)

# Save all comparisons
output = pd.concat(all_results, ignore_index=True)

output.to_csv(
    BASE_DIR / "stability_comparison.csv",
    index=False
)

# --------------------------------------------------
# Noise assignment stability
# --------------------------------------------------

print("\n" + "=" * 75)
print("NOISE ASSIGNMENT COMPARISON")
print("=" * 75)

for config_a, config_b in [
    (CONFIGS[0], CONFIGS[1]),
    (CONFIGS[0], CONFIGS[2]),
]:

    noise_a = merged[config_a].to_numpy() == -1
    noise_b = merged[config_b].to_numpy() == -1

    both_noise = np.sum(noise_a & noise_b)
    noise_a_only = np.sum(noise_a & ~noise_b)
    noise_b_only = np.sum(~noise_a & noise_b)
    neither_noise = np.sum(~noise_a & ~noise_b)

    print(f"\n{config_a} vs {config_b}")
    print(f"Noise in both: {both_noise}")
    print(f"Noise only in first: {noise_a_only}")
    print(f"Noise only in second: {noise_b_only}")
    print(f"Assigned in both: {neither_noise}")

print("\nSaved stability_comparison.csv")
