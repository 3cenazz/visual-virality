
from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
import hdbscan

from PIL import Image, ImageDraw

warnings.filterwarnings("ignore", category=FutureWarning)

# ==================================================
# SETTINGS
# ==================================================

DATA_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
)

CSV_PATH = BASE_DIR / "clustered_embeddings.csv"
EMBEDDINGS_PATH = BASE_DIR / "umap_reduced.npy"
LABELS_PATH = BASE_DIR / "cluster_labels.npy"

IMAGE_ROOT = DATA_ROOT / "dataset/images"

TARGET_CLUSTER = 2

OUTPUT_DIR = BASE_DIR / "cluster_2_subclustering"

RANDOM_STATE = 42

CONFIGURATIONS = [
    (10, 3),
    (15, 3),
    (20, 3),
    (15, 5),
    (25, 5),
]

SAMPLES_PER_SUBCLUSTER = 20

COLUMNS = 5
CELL_WIDTH = 220
CELL_HEIGHT = 190
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 145


# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading original clustering results...")

df = pd.read_csv(CSV_PATH)
embeddings = np.load(EMBEDDINGS_PATH)
original_labels = np.load(LABELS_PATH)

if not (
    len(df) == len(embeddings) == len(original_labels)
):
    raise ValueError("Dataset files have different lengths.")

if not np.array_equal(
    df["cluster"].to_numpy(),
    original_labels
):
    raise ValueError("Cluster labels are not aligned.")

mask = df["cluster"].to_numpy() == TARGET_CLUSTER

cluster_df = df.loc[mask].copy().reset_index(drop=True)
cluster_embeddings = embeddings[mask]

print(f"Total dataset images: {len(df)}")
print(f"Cluster {TARGET_CLUSTER} images: {len(cluster_df)}")
print(f"Embedding dimensions: {cluster_embeddings.shape[1]}")

print("\nOriginal category composition:")
print(cluster_df["category"].value_counts().to_string())

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# CONTACT SHEET GENERATION
# ==================================================

def generate_contact_sheet(label, subset, output_dir):

    sample = subset.sample(
        n=min(SAMPLES_PER_SUBCLUSTER, len(subset)),
        random_state=RANDOM_STATE
    )

    images = []

    for _, item in sample.iterrows():

        path = IMAGE_ROOT / str(item["crop_filename"])

        if not path.exists():
            continue

        try:
            img = Image.open(path).convert("RGB")

            img.thumbnail(
                (IMAGE_WIDTH, IMAGE_HEIGHT),
                Image.Resampling.LANCZOS
            )

            images.append({
                "image": img.copy(),
                "filename": Path(
                    str(item["crop_filename"])
                ).name,
                "category": str(item["category"]),
            })

        except Exception as error:
            print(f"Could not load {path}: {error}")

    if not images:
        return

    rows = math.ceil(len(images) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, item in enumerate(images):

        col = i % COLUMNS
        row = i // COLUMNS

        x = col * CELL_WIDTH
        y = row * CELL_HEIGHT

        img = item["image"]

        img_x = x + (CELL_WIDTH - img.width) // 2
        img_y = y + 5

        sheet.paste(img, (img_x, img_y))

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 15),
            item["category"][:30],
            fill="black"
        )

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 32),
            item["filename"][:32],
            fill="gray"
        )

        draw.rectangle(
            [
                x, y,
                x + CELL_WIDTH - 1,
                y + CELL_HEIGHT - 1
            ],
            outline="#cccccc"
        )

    filename = (
        "noise.jpg" if label == -1
        else f"subcluster_{label}.jpg"
    )

    sheet.save(output_dir / filename, quality=90)


# ==================================================
# RUN EXPERIMENTS
# ==================================================

summary = []

print("\nStarting Cluster 2 subclustering...")

for min_cluster_size, min_samples in CONFIGURATIONS:

    experiment = (
        f"mcs_{min_cluster_size}_ms_{min_samples}"
    )

    print("\n" + "=" * 55)
    print(f"Experiment: {experiment}")
    print("=" * 55)

    experiment_dir = OUTPUT_DIR / experiment
    sheets_dir = experiment_dir / "contact_sheets"

    sheets_dir.mkdir(parents=True, exist_ok=True)

    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom"
    )

    labels = model.fit_predict(cluster_embeddings)

    result_df = cluster_df.copy()

    result_df["subcluster"] = labels
    result_df["membership_probability"] = model.probabilities_
    result_df["outlier_score"] = model.outlier_scores_

    unique_clusters = sorted(set(labels) - {-1})

    noise_count = int(np.sum(labels == -1))
    noise_percentage = noise_count / len(labels) * 100

    print(f"Subclusters: {len(unique_clusters)}")
    print(f"Noise: {noise_count} ({noise_percentage:.2f}%)")

    # Save assignments
    result_df.to_csv(
        experiment_dir / "subclustered_images.csv",
        index=False
    )

    np.save(
        experiment_dir / "subcluster_labels.npy",
        labels
    )

    # Save cluster sizes
    sizes = (
        result_df.groupby("subcluster")
        .size()
        .reset_index(name="image_count")
        .sort_values("image_count", ascending=False)
    )

    sizes["percentage_of_original_cluster"] = (
        sizes["image_count"] / len(result_df) * 100
    )

    sizes.to_csv(
        experiment_dir / "subcluster_sizes.csv",
        index=False
    )

    # Save category composition
    composition = pd.crosstab(
        result_df["subcluster"],
        result_df["category"]
    )

    composition.to_csv(
        experiment_dir / "subcluster_category_composition.csv"
    )

    # Save membership confidence summary
    confidence = (
        result_df.groupby("subcluster")
        .agg(
            image_count=("crop_filename", "count"),
            mean_probability=("membership_probability", "mean"),
            median_probability=("membership_probability", "median"),
            mean_outlier_score=("outlier_score", "mean")
        )
        .round(3)
    )

    confidence.to_csv(
        experiment_dir / "membership_summary.csv"
    )

    # Generate contact sheets
    for label in sorted(result_df["subcluster"].unique()):

        subset = result_df[
            result_df["subcluster"] == label
        ]

        generate_contact_sheet(
            label,
            subset,
            sheets_dir
        )

    summary.append({
        "experiment": experiment,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "n_subclusters": len(unique_clusters),
        "noise_count": noise_count,
        "noise_percentage": noise_percentage,
    })

    print(f"Saved results to {experiment_dir}")


# ==================================================
# SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "comparison_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("CLUSTER 2 EXPERIMENT COMPARISON")
print("=" * 65)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nAll experiments completed!")
print(f"Results saved in:\n{OUTPUT_DIR}")
