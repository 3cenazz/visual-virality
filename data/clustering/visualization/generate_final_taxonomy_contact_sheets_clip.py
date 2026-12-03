from pathlib import Path
from collections import defaultdict
import csv
import re
import math

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont, ImageOps

# Resolve paths relative to the data/ directory.
DATA_ROOT = Path(__file__).resolve().parents[2]

TAXONOMY_CSV = (
    DATA_ROOT
    / "dataset/clustering/clip_pca50_umap30_hdbscan/final_visual_taxonomy.csv"
)

IMAGE_ROOT = DATA_ROOT / "dataset/images"

OUTPUT_DIR = (
    DATA_ROOT
    / "dataset/clustering/clip_pca50_umap30_hdbscan/final_taxonomy_contact_sheets"
)

# Contact sheet layout.
COLS = 10
ROWS = 10
IMAGES_PER_SHEET = COLS * ROWS

TILE_WIDTH = 180
TILE_HEIGHT = 150
IMAGE_WIDTH = 168
IMAGE_HEIGHT = 112

MARGIN = 24
HEADER_HEIGHT = 90

SHEET_WIDTH = MARGIN * 2 + COLS * TILE_WIDTH
SHEET_HEIGHT = HEADER_HEIGHT + ROWS * TILE_HEIGHT + MARGIN

UNASSIGNED_PREFIX = "Unassigned - "

# The images live in the shared OneDrive folder ("Files On-Demand"). Loading them
# one by one is very slow, so each sheet's images are fetched in parallel, and
# files that were cloud-only are made cloud-only again after the sheet is saved,
# so the whole dataset (~11 GB) never has to fit on disk.
LOAD_WORKERS = 32
SF_DATALESS = 0x40000000  # macOS st_flags bit for cloud-only placeholder files

EVICT_SWIFT = r"""
import Foundation
for p in CommandLine.arguments.dropFirst() {
  try? FileManager.default.evictUbiquitousItem(at: URL(fileURLWithPath: p))
}
"""


def build_evict_helper():
    """Compile a tiny Swift tool that turns downloaded OneDrive files back into cloud-only ones (macOS)."""
    if sys.platform != "darwin" or not shutil.which("swiftc"):
        return None
    folder = tempfile.mkdtemp(prefix="evict_")
    source = os.path.join(folder, "evict.swift")
    exe = os.path.join(folder, "evict")
    with open(source, "w") as f:
        f.write(EVICT_SWIFT)
    if subprocess.run(["swiftc", "-O", source, "-o", exe], capture_output=True).returncode != 0:
        print("Could not build evict helper; downloaded images will stay on disk.")
        return None
    return exe


def load_thumbnail(image_path):
    """Return (thumbnail or exception, path if the file was cloud-only before)."""
    try:
        was_cloud = bool(os.stat(image_path).st_flags & SF_DATALESS)
    except OSError:
        was_cloud = False
    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            thumbnail = ImageOps.contain(
                image,
                (IMAGE_WIDTH, IMAGE_HEIGHT),
                method=Image.Resampling.LANCZOS
            )
        return thumbnail, (str(image_path) if was_cloud else None)
    except Exception as error:
        return error, None


def slugify(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def load_font(size):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser(
        description="Generate contact sheets for the CLIP visual taxonomy."
    )
    parser.add_argument(
        "--unassigned",
        action="store_true",
        help="Only render the unassigned (noise) images instead of the taxonomy "
             "categories. Index files get the suffix _unassigned.",
    )
    args = parser.parse_args()
    suffix = "_unassigned" if args.unassigned else ""

    if not TAXONOMY_CSV.exists():
        raise FileNotFoundError(f"Taxonomy CSV not found: {TAXONOMY_CSV}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    evict = build_evict_helper()
    pool = ThreadPoolExecutor(LOAD_WORKERS)

    font_title = load_font(25)
    font_subtitle = load_font(15)
    font_filename = load_font(10)

    # Group assigned images by final visual category.
    categories = defaultdict(list)
    unassigned_count = 0

    with TAXONOMY_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        required_columns = {"crop_filename", "visual_category"}
        missing_columns = required_columns - set(reader.fieldnames or [])

        if missing_columns:
            raise ValueError(
                f"Missing required CSV columns: {sorted(missing_columns)}"
            )

        for row in reader:
            category = (row.get("visual_category") or "").strip()
            crop_filename = (row.get("crop_filename") or "").strip()

            if not crop_filename or not category:
                continue

            if category.startswith(UNASSIGNED_PREFIX) != args.unassigned:
                unassigned_count += 1
                continue

            categories[category].append(crop_filename)

    if not categories:
        raise RuntimeError("No assigned visual categories found.")

    index_rows = []
    missing_rows = []

    total_assigned = sum(len(items) for items in categories.values())
    generated_sheets = 0
    processed_images = 0

    print("=" * 65)
    print("FINAL TAXONOMY CONTACT SHEET GENERATION")
    print("=" * 65)
    print(f"Categories: {len(categories)}")
    print(f"Assigned images: {total_assigned}")
    print(f"Images excluded: {unassigned_count}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 65)

    for category_number, category in enumerate(sorted(categories), start=1):
        filenames = sorted(categories[category])
        category_slug = slugify(category)

        number_of_sheets = math.ceil(len(filenames) / IMAGES_PER_SHEET)

        print(
            f"\n[{category_number}/{len(categories)}] "
            f"{category}: {len(filenames)} images, "
            f"{number_of_sheets} sheet(s)"
        )

        for sheet_number in range(number_of_sheets):
            start = sheet_number * IMAGES_PER_SHEET
            sheet_files = filenames[start:start + IMAGES_PER_SHEET]

            sheet_name = f"{category_slug}_{sheet_number + 1:02d}.jpg"
            sheet_path = OUTPUT_DIR / sheet_name

            canvas = Image.new(
                "RGB",
                (SHEET_WIDTH, SHEET_HEIGHT),
                "white"
            )
            draw = ImageDraw.Draw(canvas)

            draw.text(
                (MARGIN, 18),
                category,
                fill="black",
                font=font_title
            )

            draw.text(
                (MARGIN, 55),
                f"{len(filenames)} images | "
                f"Sheet {sheet_number + 1}/{number_of_sheets}",
                fill="gray",
                font=font_subtitle
            )

            loaded = list(pool.map(
                load_thumbnail,
                [IMAGE_ROOT / relative_path for relative_path in sheet_files]
            ))

            for position, relative_path in enumerate(sheet_files):
                col = position % COLS
                row = position // COLS

                x = MARGIN + col * TILE_WIDTH
                y = HEADER_HEIGHT + row * TILE_HEIGHT

                image_path = IMAGE_ROOT / relative_path
                cell_number = position + 1

                try:
                    thumbnail = loaded[position][0]
                    if isinstance(thumbnail, Exception):
                        raise thumbnail

                    image_x = x + (TILE_WIDTH - thumbnail.width) // 2
                    image_y = y + 3 + (IMAGE_HEIGHT - thumbnail.height) // 2

                    canvas.paste(thumbnail, (image_x, image_y))

                    # Draw the original crop filename below the thumbnail.
                    filename_label = Path(relative_path).name

                    if len(filename_label) > 27:
                        filename_label = filename_label[:24] + "..."

                    draw.text(
                        (x + 4, y + IMAGE_HEIGHT + 8),
                        filename_label,
                        fill="black",
                        font=font_filename
                    )

                    index_rows.append({
                        "category": category,
                        "crop_filename": relative_path,
                        "sheet": sheet_name,
                        "cell": cell_number,
                        "status": "included"
                    })

                    processed_images += 1

                except Exception as error:
                    draw.text(
                        (x + 5, y + 35),
                        "IMAGE MISSING",
                        fill="red",
                        font=font_subtitle
                    )

                    missing_rows.append({
                        "category": category,
                        "crop_filename": relative_path,
                        "expected_path": str(image_path),
                        "error": str(error)
                    })

                    index_rows.append({
                        "category": category,
                        "crop_filename": relative_path,
                        "sheet": sheet_name,
                        "cell": cell_number,
                        "status": "missing"
                    })

            canvas.save(
                sheet_path,
                "JPEG",
                quality=90,
                optimize=True
            )

            generated_sheets += 1
            print(f"  Saved: {sheet_name}")

            to_evict = [path for _, path in loaded if path]
            if evict and to_evict:
                subprocess.run([evict, *to_evict], capture_output=True)

    pool.shutdown()

    # Save an index mapping every taxonomy image to its contact sheet.
    index_path = OUTPUT_DIR / f"contact_sheet_index{suffix}.csv"

    with index_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "crop_filename",
                "sheet",
                "cell",
                "status"
            ]
        )
        writer.writeheader()
        writer.writerows(index_rows)

    # Save missing-image report.
    missing_path = OUTPUT_DIR / f"missing_images{suffix}.csv"

    with missing_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "crop_filename",
                "expected_path",
                "error"
            ]
        )
        writer.writeheader()
        writer.writerows(missing_rows)

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)
    print(f"Categories: {len(categories)}")
    print(f"Contact sheets generated: {generated_sheets}")
    print(f"Images successfully included: {processed_images}")
    print(f"Missing images: {len(missing_rows)}")
    print(f"Images excluded: {unassigned_count}")
    print(f"\nOutput directory:\n{OUTPUT_DIR}")
    print(f"\nImage index:\n{index_path}")
    print(f"Missing-image report:\n{missing_path}")


if __name__ == "__main__":
    main()
