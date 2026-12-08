#!/usr/bin/env python3
"""
Build the CLIP visual taxonomy by merging the 22 baseline CLIP clusters into
13 visual categories, grouped under 5 primary categories.

No subclustering is done. Instead, related clusters are merged:
- Data-driven merges: re-running HDBSCAN on the same UMAP space with
  min_cluster_size=200 merges exactly these clusters (7+8, 11+12, 13+14, 18+19);
  15+17 is the pair with the closest cluster centroids.
- Content-based merges (from the contact sheets): 1+6 (comics), 16 joins the
  cartoons, 3+4+5 (recurring page furniture).
Small coherent clusters (e.g. crosswords) are kept as their own category
instead of being dropped to noise, as a larger min_cluster_size would do.

Input:
    dataset/clustering/clip_pca50_umap30_hdbscan/clustered_embeddings.csv

Output:
    dataset/clustering/clip_pca50_umap30_hdbscan/final_visual_taxonomy.csv
    (same columns as the ResNet-18 final_visual_taxonomy.csv)
"""

from pathlib import Path

import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2]

CLUSTERING_DIR = DATA_ROOT / "dataset/clustering/clip_pca50_umap30_hdbscan"
ORIGINAL_FILE = CLUSTERING_DIR / "clustered_embeddings.csv"
OUTPUT_FILE = CLUSTERING_DIR / "final_visual_taxonomy.csv"

# visual category -> (primary category, original CLIP clusters)
TAXONOMY = {
    "Crossword and Word Puzzles": ("Puzzles and Comics", [0]),
    "Comic Strips and Comic Pages": ("Puzzles and Comics", [1, 6]),
    "Editorial, Gag and Children's Cartoons": ("Puzzles and Comics", [7, 8, 16]),
    "Male Portraits": ("Portraits", [2]),
    "Female Portraits": ("Portraits", [20]),
    "Portrait-based Article Layouts": ("Portraits", [9]),
    "Group, Event and Sports Photographs": ("Press Photographs", [11, 12]),
    "Buildings, Scenes and Real Estate": ("Press Photographs", [13, 14]),
    "Women's Full-figure and Fashion Photographs": ("Press Photographs", [21]),
    "Department Store Fashion Ads": ("Advertising", [10]),
    "Isolated Products and Fashion Figures": ("Advertising", [18, 19]),
    "Household, Food and Cosmetics Ads": ("Advertising", [15, 17]),
    "Headers, Banners and Maps": ("Layout Elements", [3, 4, 5]),
}

NOISE_LABEL = "Unassigned - Original Noise"
NOISE_PRIMARY = "Original Noise"


def main():
    df = pd.read_csv(ORIGINAL_FILE)

    if df["crop_filename"].duplicated().any():
        raise ValueError("Duplicate crop_filename values in clustering CSV.")

    cluster_to_category = {}
    cluster_to_primary = {}
    for category, (primary, clusters) in TAXONOMY.items():
        for cluster in clusters:
            if cluster in cluster_to_category:
                raise ValueError(f"Cluster {cluster} is mapped twice.")
            cluster_to_category[cluster] = category
            cluster_to_primary[cluster] = primary

    found = set(df["cluster"].unique()) - {-1}
    if found != set(cluster_to_category):
        raise ValueError(
            f"Clusters in data {sorted(found)} do not match the taxonomy "
            f"{sorted(cluster_to_category)}."
        )

    df["original_cluster"] = df["cluster"]
    df["primary_visual_category"] = df["original_cluster"].map(cluster_to_primary).fillna(NOISE_PRIMARY)
    df["visual_category"] = df["original_cluster"].map(cluster_to_category).fillna(NOISE_LABEL)
    df["taxonomy_level"] = "Merged cluster"
    df.loc[df["original_cluster"] == -1, "taxonomy_level"] = "Noise"

    columns = [
        "source_filename",
        "publication_date",
        "page_number",
        "crop_filename",
        "publisher",
        "original_cluster",
        "primary_visual_category",
        "visual_category",
        "taxonomy_level",
        "membership_probability",
        "outlier_score",
    ]
    final = df[columns].copy()

    assert len(final) == len(df)
    assert final["crop_filename"].is_unique
    assert final["visual_category"].notna().all()

    final.to_csv(OUTPUT_FILE, index=False)

    print("\n======================================")
    print("CLIP VISUAL TAXONOMY CREATED")
    print("======================================")
    print(f"Total images: {len(final)}")
    print(f"Visual categories (excluding noise): {len(TAXONOMY)}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nImages by primary and visual category:")
    print(
        final.groupby(["primary_visual_category", "visual_category"])
        .size()
        .to_string()
    )


if __name__ == "__main__":
    main()
