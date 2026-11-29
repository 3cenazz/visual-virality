from pathlib import Path
import math
import random

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

# --------------------------------------------------
# Paths and settings
# --------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan/clustered_embeddings.csv"
)

IMAGE_ROOT = DATA_ROOT / "dataset/images"

OUTPUT_DIR = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan/contact_sheets_sample"
)

SAMPLES_PER_CLUSTER = 30
RANDOM_SEED = 42

# Contact sheet layout
COLUMNS = 6
CELL_WIDTH = 220
CELL_HEIGHT = 190
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 145

# --------------------------------------------------
# Load data
# --------------------------------------------------

print("Loading clustering results...")

df = pd.read_csv(CSV_PATH)

required_columns = ["cluster", "crop_filename", "category"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing CSV columns: {missing_columns}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = random.Random(RANDOM_SEED)

print(f"Total images: {len(df)}")
print(f"Clusters found: {sorted(df['cluster'].unique())}")
print()

# --------------------------------------------------
# Generate one contact sheet per cluster
# --------------------------------------------------

def generate_contact_sheet(cluster_label, cluster_df):

    sample_size = min(SAMPLES_PER_CLUSTER, len(cluster_df))

    # Reproducible random sampling
    sampled = cluster_df.sample(
        n=sample_size,
        random_state=RANDOM_SEED
    )

    images = []

    for _, row in sampled.iterrows():

        image_path = IMAGE_ROOT / str(row["crop_filename"])

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        try:
            img = Image.open(image_path).convert("RGB")
            img.thumbnail(
                (IMAGE_WIDTH, IMAGE_HEIGHT),
                Image.Resampling.LANCZOS
            )

            images.append({
                "image": img.copy(),
                "filename": Path(str(row["crop_filename"])).name,
                "category": str(row["category"])
            })

        except Exception as e:
            print(f"Could not load {image_path}: {e}")

    if not images:
        print(f"Cluster {cluster_label}: no images could be loaded.")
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

        # Center image in its cell
        img_x = x + (CELL_WIDTH - img.width) // 2
        img_y = y + 5

        sheet.paste(img, (img_x, img_y))

        # Category and filename
        category_text = item["category"]
        filename_text = item["filename"]

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 15),
            category_text[:30],
            fill="black",
            font=font
        )

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 32),
            filename_text[:32],
            fill="gray",
            font=font
        )

        # Cell separator
        draw.rectangle(
            [x, y, x + CELL_WIDTH - 1, y + CELL_HEIGHT - 1],
            outline="#cccccc"
        )

    # Save sheet
    if cluster_label == -1:
        filename = "noise.jpg"
    else:
        filename = f"cluster_{cluster_label}.jpg"

    output_path = OUTPUT_DIR / filename
    sheet.save(output_path, quality=90)

    print(
        f"Cluster {cluster_label}: "
        f"{len(images)} images saved -> {output_path.name}"
    )


# --------------------------------------------------
# Process every cluster, including noise
# --------------------------------------------------

print("Generating sample contact sheets...\n")

cluster_labels = sorted(df["cluster"].unique())

for cluster_label in cluster_labels:

    cluster_df = df[df["cluster"] == cluster_label]

    print(
        f"Processing cluster {cluster_label} "
        f"({len(cluster_df)} total images)..."
    )

    generate_contact_sheet(cluster_label, cluster_df)

print("\nFinished!")
print(f"Contact sheets saved in:\n{OUTPUT_DIR}")