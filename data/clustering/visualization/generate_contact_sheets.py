import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import math

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = DATA_ROOT / "dataset/clustering/resnet18_pca50_umap30_hdbscan/clustered_embeddings.csv"
IMAGE_ROOT = DATA_ROOT / "dataset/images"
OUTPUT_DIR = DATA_ROOT / "dataset/clustering/resnet18_pca50_umap30_hdbscan/contact_sheets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# CONTACT SHEET SETTINGS
# --------------------------------------------------

IMAGES_PER_SHEET = 100
COLS = 10
THUMB_WIDTH = 180
THUMB_HEIGHT = 140
TEXT_HEIGHT = 45
PADDING = 10

CELL_WIDTH = THUMB_WIDTH + PADDING
CELL_HEIGHT = THUMB_HEIGHT + TEXT_HEIGHT + PADDING

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading clustering results...")

df = pd.read_csv(CSV_PATH)

print(f"Images in CSV: {len(df)}")

# --------------------------------------------------
# IMAGE GENERATION
# --------------------------------------------------

def create_contact_sheet(cluster_label, group):

    group = group.reset_index(drop=True)

    total_images = len(group)
    total_sheets = math.ceil(total_images / IMAGES_PER_SHEET)

    print(f"\nCluster {cluster_label}: {total_images} images")
    print(f"Generating {total_sheets} contact sheet(s)...")

    for sheet_idx in range(total_sheets):

        start = sheet_idx * IMAGES_PER_SHEET
        end = min(start + IMAGES_PER_SHEET, total_images)

        batch = group.iloc[start:end]

        rows = math.ceil(len(batch) / COLS)

        sheet_width = COLS * CELL_WIDTH
        sheet_height = rows * CELL_HEIGHT

        sheet = Image.new(
            "RGB",
            (sheet_width, sheet_height),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        try:
            font = ImageFont.truetype("Arial.ttf", 12)
        except OSError:
            font = ImageFont.load_default()

        for i, row in enumerate(batch.itertuples()):

            image_path = IMAGE_ROOT / row.crop_filename

            if not image_path.exists():
                print(f"Missing image: {image_path}")
                continue

            try:
                img = Image.open(image_path).convert("RGB")
                img.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

                col = i % COLS
                row_idx = i // COLS

                x = col * CELL_WIDTH
                y = row_idx * CELL_HEIGHT

                # Center image inside thumbnail area
                img_x = x + (THUMB_WIDTH - img.width) // 2
                img_y = y + (THUMB_HEIGHT - img.height) // 2

                sheet.paste(img, (img_x, img_y))

                filename = Path(row.crop_filename).name

                # Display filename and metadata
                text = (
                    f"{filename[:26]}\n"
                    f"Date: {row.publication_date} | "
                    f"Page: {row.page_number}"
                )

                draw.text(
                    (x, y + THUMB_HEIGHT + 3),
                    text,
                    fill="black",
                    font=font
                )

            except Exception as e:
                print(f"Error processing {image_path}: {e}")

        # Save contact sheet
        if cluster_label == -1:
            cluster_name = "noise"
        else:
            cluster_name = f"cluster_{cluster_label}"

        output_path = OUTPUT_DIR / (
            f"{cluster_name}_sheet_{sheet_idx + 1:03d}.jpg"
        )

        sheet.save(output_path, quality=90)

        print(f"Saved: {output_path}")

# --------------------------------------------------
# GENERATE ALL CLUSTERS
# --------------------------------------------------

print("\nGenerating contact sheets for all clusters...")

for cluster_label in sorted(df["cluster"].unique()):

    group = df[df["cluster"] == cluster_label]

    create_contact_sheet(cluster_label, group)

print("\n" + "=" * 50)
print("CONTACT SHEETS GENERATED SUCCESSFULLY")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 50)

