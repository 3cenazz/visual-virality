from pathlib import Path
import pandas as pd
import numpy as np

DATA_ROOT = Path(__file__).resolve().parents[2]

CLUSTERING_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
)

ORIGINAL_FILE = CLUSTERING_DIR / "clustered_embeddings.csv"

# Selected subclustering configurations
CLUSTER2_FILE = (
    CLUSTERING_DIR
    / "cluster_2_subclustering/mcs_20_ms_3/subclustered_images.csv"
)

CLUSTER5_FILE = (
    CLUSTERING_DIR
    / "cluster_5_subclustering/mcs_100_ms_5/subclustered_images.csv"
)

OUTPUT_FILE = CLUSTERING_DIR / "final_visual_taxonomy.csv"

# Original cluster descriptions
ORIGINAL_CATEGORIES = {
    0: "Newspaper Headers and Banners",
    1: "Multi-panel Comics",
    2: "Portrait-based Editorial Layouts",
    3: "Single-panel Gag Cartoons",
    4: "Individual Portraits",
    5: "Photographic and Editorial Images",
    6: "Informational Graphics and Reference Materials",
    7: "Fashion and Apparel Illustrations",
    -1: "Unassigned - Original Noise",
}

# Cluster 2 subcluster descriptions
CLUSTER2_CATEGORIES = {
    0: "Portrait Grids and Multi-portrait Strips",
    1: "Portrait-based Editorial Article Layouts",
}

# Cluster 5 subcluster descriptions
CLUSTER5_CATEGORIES = {
    0: "Food and Tableware",
    1: "Retail Products and Household Appliances",
    2: "Buildings and Architecture",
    3: "Landscapes and Outdoor Views",
    4: "Group and Social Photographs",
    5: "Individual and Two-person Portraits",
}

# Load original results
original = pd.read_csv(ORIGINAL_FILE)

if original["crop_filename"].duplicated().any():
    raise ValueError("Duplicate crop_filename values in original CSV.")

original["original_cluster"] = original["cluster"]
original["subcluster"] = pd.Series(
    pd.NA, index=original.index, dtype="Int64"
)
original["visual_category"] = original["original_cluster"].map(
    ORIGINAL_CATEGORIES
)

# Load selected subclustering results
cluster2 = pd.read_csv(CLUSTER2_FILE)
cluster5 = pd.read_csv(CLUSTER5_FILE)

def apply_subclusters(
    original_df,
    subcluster_df,
    original_cluster,
    category_mapping
):
    subset = original_df[
        original_df["original_cluster"] == original_cluster
    ]

    if len(subset) != len(subcluster_df):
        raise ValueError(
            f"Image count mismatch for Cluster {original_cluster}: "
            f"{len(subset)} original vs {len(subcluster_df)} subclustered."
        )

    if set(subset["crop_filename"]) != set(
        subcluster_df["crop_filename"]
    ):
        raise ValueError(
            f"Image identity mismatch for Cluster {original_cluster}."
        )

    indexed = subcluster_df.set_index("crop_filename")

    mask = original_df["original_cluster"] == original_cluster
    filenames = original_df.loc[mask, "crop_filename"]

    labels = filenames.map(indexed["subcluster"]).astype("Int64")
    probabilities = filenames.map(
        indexed["membership_probability"]
    )
    outlier_scores = filenames.map(indexed["outlier_score"])

    original_df.loc[mask, "subcluster"] = labels.to_numpy()
    original_df.loc[mask, "membership_probability"] = (
        probabilities.to_numpy()
    )
    original_df.loc[mask, "outlier_score"] = (
        outlier_scores.to_numpy()
    )

    def get_category(label):
        if pd.isna(label):
            return "Unassigned - Subcluster Noise"
        label = int(label)
        return category_mapping.get(
            label,
            "Unassigned - Subcluster Noise"
        )

    original_df.loc[mask, "visual_category"] = labels.map(
        get_category
    ).to_numpy()


# Apply selected subclusters
apply_subclusters(
    original, cluster2, 2, CLUSTER2_CATEGORIES
)

apply_subclusters(
    original, cluster5, 5, CLUSTER5_CATEGORIES
)

# Preserve original noise as unassigned
original.loc[
    original["original_cluster"] == -1,
    "visual_category"
] = "Unassigned - Original Noise"

# Add hierarchy level
original["taxonomy_level"] = "Primary cluster"

original.loc[
    original["original_cluster"].isin([2, 5]),
    "taxonomy_level"
] = "Subcluster"

# Select useful columns
columns = [
    "source_filename",
    "publication_date",
    "page_number",
    "crop_filename",
    "publisher",
    "original_cluster",
    "subcluster",
    "visual_category",
    "taxonomy_level",
    "membership_probability",
    "outlier_score",
]

final = original[columns].copy()

# Validation
assert len(final) == len(original)
assert final["crop_filename"].is_unique
assert final["visual_category"].notna().all()

final.to_csv(OUTPUT_FILE, index=False)

print("\n======================================")
print("FINAL VISUAL TAXONOMY CREATED")
print("======================================")
print(f"Total images: {len(final)}")
print(f"Output: {OUTPUT_FILE}")

print("\nImages by visual category:")
print(
    final["visual_category"]
    .value_counts()
    .to_string()
)

print("\nImages by original cluster and subcluster:")
print(
    final.groupby(
        ["original_cluster", "subcluster"],
        dropna=False
    ).size().to_string()
)

print("\nNoise counts:")
print(
    final[
        final["visual_category"].str.startswith("Unassigned")
    ]["visual_category"].value_counts().to_string()
)
