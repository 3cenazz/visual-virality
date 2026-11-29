
from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
import hdbscan

from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ==================================================
# 1. PATHS AND SETTINGS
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

OUTPUT_DIR = BASE_DIR / "cluster_5_subclustering"

TARGET_CLUSTER = 5
SAMPLES_PER_SUBCLUSTER = 25
RANDOM_STATE = 42

# HDBSCAN configurations: (min_cluster_size, min_samples)
CONFIGURATIONS = [
    (50, 5),
    (100, 5),
    (150, 5),
    (100, 10),
    (100, 15),
]

# Contact sheet settings
COLUMNS = 5
CELL_WIDTH = 220
CELL_HEIGHT = 190
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 145


# ==================================================
# 2. LOAD AND VALIDATE DATA
# ==================================================

print("\nLoading original clustering results...")

df = pd.read_csv(CSV_PATH)
embeddings = np.load(EMBEDDINGS_PATH)
original_labels = np.load(LABELS_PATH)

if len(df) != len(embeddings):
    raise ValueError(
        f"CSV has {len(df)} rows but embeddings have "
        f"{len(embeddings)} rows. Cannot guarantee alignment."
    )

if len(df) != len(original_labels):
    raise ValueError(
        "CSV and original cluster labels have different lengths."
    )

if not np.array_equal(
    df["cluster"].to_numpy(),
    original_labels
):
    raise ValueError(
        "CSV cluster labels do not match cluster_labels.npy. "
        "Check row alignment before proceeding."
    )

if "crop_filename" not in df.columns or "category" not in df.columns:
    raise ValueError("Required CSV columns are missing.")

# Select only original Cluster 5
mask = df["cluster"].to_numpy() == TARGET_CLUSTER

cluster5_df = df.loc[mask].copy().reset_index(drop=True)
cluster5_embeddings = embeddings[mask]

print(f"Total dataset images: {len(df)}")
print(f"Cluster 5 images: {len(cluster5_df)}")
print(f"Embedding dimensions: {cluster5_embeddings.shape[1]}")

if len(cluster5_df) == 0:
    raise ValueError("No images found in Cluster 5.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. METRICS
# ==================================================

def evaluate_clustering(true_labels, predicted_labels):

    # All images: HDBSCAN noise is treated as one label.
    all_metrics = {
        "homogeneity_all": homogeneity_score(
            true_labels, predicted_labels
        ),
        "completeness_all": completeness_score(
            true_labels, predicted_labels
        ),
        "v_measure_all": v_measure_score(
            true_labels, predicted_labels
        ),
        "ari_all": adjusted_rand_score(
            true_labels, predicted_labels
        ),
    }

    # Only images assigned to a subcluster
    non_noise = predicted_labels != -1

    if non_noise.sum() > 0:
        retained_true = true_labels[non_noise]
        retained_predicted = predicted_labels[non_noise]

        retained_metrics = {
            "homogeneity_retained": homogeneity_score(
                retained_true, retained_predicted
            ),
            "completeness_retained": completeness_score(
                retained_true, retained_predicted
            ),
            "v_measure_retained": v_measure_score(
                retained_true, retained_predicted
            ),
            "ari_retained": adjusted_rand_score(
                retained_true, retained_predicted
            ),
        }
    else:
        retained_metrics = {
            "homogeneity_retained": np.nan,
            "completeness_retained": np.nan,
            "v_measure_retained": np.nan,
            "ari_retained": np.nan,
        }

    return {**all_metrics, **retained_metrics}


# ==================================================
# 4. CONTACT SHEET GENERATION
# ==================================================

def generate_contact_sheet(
    subcluster_label,
    subcluster_df,
    output_folder
):

    sample_size = min(
        SAMPLES_PER_SUBCLUSTER,
        len(subcluster_df)
    )

    sampled = subcluster_df.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    images = []

    for _, item in sampled.iterrows():

        image_path = IMAGE_ROOT / str(item["crop_filename"])

        if not image_path.exists():
            continue

        try:
            img = Image.open(image_path).convert("RGB")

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
            print(f"Could not load {image_path}: {error}")

    if not images:
        print(f"  No images loaded for subcluster {subcluster_label}")
        return

    rows = math.ceil(len(images) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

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
            fill="black",
            font=font
        )

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 32),
            item["filename"][:32],
            fill="gray",
            font=font
        )

        draw.rectangle(
            [
                x,
                y,
                x + CELL_WIDTH - 1,
                y + CELL_HEIGHT - 1
            ],
            outline="#cccccc"
        )

    if subcluster_label == -1:
        filename = "noise.jpg"
    else:
        filename = f"subcluster_{subcluster_label}.jpg"

    sheet.save(
        output_folder / filename,
        quality=90
    )


# ==================================================
# 5. RUN HDBSCAN EXPERIMENTS
# ==================================================

summary_results = []

true_categories = cluster5_df["category"].to_numpy()

print("\nStarting Cluster 5 subclustering experiments...")

for min_cluster_size, min_samples in CONFIGURATIONS:

    experiment_name = (
        f"mcs_{min_cluster_size}_ms_{min_samples}"
    )

    print("\n" + "=" * 55)
    print(f"Experiment: {experiment_name}")
    print("=" * 55)

    experiment_dir = OUTPUT_DIR / experiment_name
    sheets_dir = experiment_dir / "contact_sheets"

    experiment_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # Run HDBSCAN on Cluster 5 embeddings only
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    subcluster_labels = model.fit_predict(
        cluster5_embeddings
    )

    membership_probabilities = model.probabilities_
    outlier_scores = model.outlier_scores_

    # Basic statistics
    unique_labels = sorted(
        set(subcluster_labels) - {-1}
    )

    n_clusters = len(unique_labels)
    noise_count = int(
        np.sum(subcluster_labels == -1)
    )

    noise_percentage = (
        noise_count / len(subcluster_labels) * 100
    )

    print(f"Subclusters: {n_clusters}")
    print(
        f"Noise: {noise_count} "
        f"({noise_percentage:.2f}%)"
    )

    # Evaluate against original categories
    metrics = evaluate_clustering(
        true_categories,
        subcluster_labels
    )

    # Store experiment summary
    result = {
        "experiment": experiment_name,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "n_images": len(cluster5_df),
        "n_subclusters": n_clusters,
        "noise_count": noise_count,
        "noise_percentage": noise_percentage,
        **metrics,
    }

    summary_results.append(result)

    # Save labels and probabilities
    result_df = cluster5_df.copy()

    result_df["subcluster"] = subcluster_labels
    result_df["membership_probability"] = (
        membership_probabilities
    )
    result_df["outlier_score"] = outlier_scores

    result_df.to_csv(
        experiment_dir / "subclustered_images.csv",
        index=False
    )

    np.save(
        experiment_dir / "subcluster_labels.npy",
        subcluster_labels
    )

    # Save subcluster sizes
    sizes = (
        result_df.groupby("subcluster")
        .size()
        .reset_index(name="image_count")
        .sort_values("image_count", ascending=False)
    )

    sizes["percentage_of_cluster5"] = (
        sizes["image_count"] / len(result_df) * 100
    )

    sizes.to_csv(
        experiment_dir / "subcluster_sizes.csv",
        index=False
    )

    # Save category composition per subcluster
    composition = pd.crosstab(
        result_df["subcluster"],
        result_df["category"]
    )

    composition.to_csv(
        experiment_dir / "subcluster_category_composition.csv"
    )

    # Generate sample contact sheets
    print("Generating contact sheets...")

    for label in sorted(result_df["subcluster"].unique()):

        subset = result_df[
            result_df["subcluster"] == label
        ]

        generate_contact_sheet(
            label,
            subset,
            sheets_dir
        )

    print(f"Results saved in: {experiment_dir}")


# ==================================================
# 6. SAVE COMPARISON SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    OUTPUT_DIR / "comparison_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("EXPERIMENT COMPARISON")
print("=" * 65)

columns_to_display = [
    "experiment",
    "n_subclusters",
    "noise_percentage",
    "v_measure_all",
    "ari_all",
    "v_measure_retained",
    "ari_retained",
]

print(
    summary_df[columns_to_display].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nAll experiments completed!")
print(f"Results directory:\n{OUTPUT_DIR}")
