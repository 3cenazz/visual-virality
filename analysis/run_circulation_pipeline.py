"""
Run mage repetition detection, circulation and regression.

Examples
--------
# Pixel matching
python -m analysis.run_circulation_pipeline --rep pixel

# Embedding matching
python -m analysis.run_circulation_pipeline --rep embed

# Issue circulation using previously generated image IDs
python -m analysis.run_circulation_pipeline --circ issue \
    --image-ids dataset/circulation/repetition_pixel.csv

# Publisher circulation
python -m analysis.run_circulation_pipeline \
    --circ publisher \
    --image-ids dataset/circulation/repetition_pixel.csv

# Temporal circulation, grouped by week
python -m analysis.run_circulation_pipeline \
    --circ time --time-frequency W \
    --image-ids dataset/circulation/repetition_pixel.csv

# Run regression using publisher-level surprisal scores after issue circulation
python -m analysis.run_circulation_pipeline \
    --circ issue --circreg --surprisal-level publisher\
    --image-ids dataset/circulation/repetition_pixel.csv

Example one full pipeline
--------
- Date range: 1956-01-01 to 1956-02-31
- Category: Unassigned - Original Noise
- Image repetition: pixel
- Circulation: issue
- Calculate correlation & regression using kde_knn10 and softmax_knn10

python -m analysis.run_circulation_pipeline \
    --rep pixel \
    --category "Unassigned - Original Noise" \
    --circ issue \
    --start-date 1956-01-01 \
    --end-date 1956-03-31 \
    --circreg \
    --surprisal-level category
    --surprisal-cols kde_knn10_7d kde_knn10_30d softmax_knn10_7d softmax_knn10_30d

    
FINALISED PIPELINE USED
python -m analysis.run_circulation_pipeline \
    --rep embed \
    --circ issue \
    --circreg \
    --surprisal-level publisher

CLIP Visual Categories:
1. Crossword and Word Puzzles
2. Comic Strips and Comic Pages
3. Editorial, Gag and Children's Cartoons
4. Male Portraits
5. Female Portraits
6. Portrait-based Article Layouts
7. Group, Event and Sports Photographs
8. Buildings, Scenes and Real Estate
9. Women's Full-figure and Fashion Photographs
10. Department Store Fashion Ads
11. Isolated Products and Fashion Figures
12. Household, Food and Cosmetics Ads
13. Headers, Banners and Maps
14. Unassigned - Original Noise
"""


from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import re

from analysis.config import (
    DATASET_DIR,
    CROPS_DIR,
    METADATA_DIR,
    EMBEDDINGS_CLIP_DIR,
    CLUSTER_CLIP_DIR
)
from analysis.image_repetition import identify_repeated_images_pixel, identify_repeated_images_embeddings
from analysis.circulation import compute_issue_circulation, compute_publisher_circulation, compute_temporal_circulation
from analysis.circulation_reg import (
    correlation_and_regression,
    add_control_features,
    DEFAULT_EXCLUDED_CATEGORIES,
)

# Paths =================================================

# set to CLIP for now
EMBEDDINGS_PATH = EMBEDDINGS_CLIP_DIR / "embeddings_clip.npy"
EMBEDDINGS_META_PATH = EMBEDDINGS_CLIP_DIR / "embeddings_clip_meta.csv"

TAXONOMY_PATH = CLUSTER_CLIP_DIR / "final_visual_taxonomy.csv"

SURPRISAL_PATH_BASE = DATASET_DIR / "surprisal"
SURPRISAL_PATHS = {
    "all": SURPRISAL_PATH_BASE / "running_dist_all_clip.csv",
    "category": SURPRISAL_PATH_BASE / "running_dist_category_clip.csv",
    "publisher": SURPRISAL_PATH_BASE / "running_dist_publisher_clip.csv",
}

OUTPUT_DIR = DATASET_DIR / "circulation"

def attach_visual_taxonomy(df):
    """
    Attach final visual taxonomy labels using crop_filename.
    """
    if "crop_filename" not in df.columns:
        raise ValueError("Cannot attach visual taxonomy: crop_filename is missing.")
    taxonomy = pd.read_csv(TAXONOMY_PATH)

    if taxonomy["crop_filename"].duplicated().any():
        raise ValueError("Duplicate crop_filename values in visual taxonomy.")
    taxonomy = taxonomy.set_index("crop_filename")

    out = df.copy()

    # Check unmatched ----------------------------------------
    # df_names = set(out["crop_filename"].dropna().astype(str))
    # taxonomy_names = set(taxonomy.index.dropna().astype(str))

    # print("\n--- Visual taxonomy matching diagnostics ---")
    # print(f"Input records: {len(out):,}")
    # print(f"Unique input filenames: {len(df_names):,}")
    # print(f"Unique taxonomy filenames: {len(taxonomy_names):,}")
    # print(f"Matching filenames: {len(df_names & taxonomy_names):,}")
    # print(f"Input-only filenames: {len(df_names - taxonomy_names):,}")
    # print(f"Taxonomy-only filenames: {len(taxonomy_names - df_names):,}")

    # print("\nExamples of unmatched input filenames:")
    # print(list(df_names - taxonomy_names)[:20])
    # --------------------------------------------------------

    # use taxonomy file as reference for categories
    out = out.drop(columns=["visual_category"], errors="ignore")
    out["visual_category"] = out["crop_filename"].map(taxonomy["visual_category"])

    unmatched = out["visual_category"].isna().sum()

    if unmatched: # will be 5307 - can ignore, these are advertisements
        print(
            f"Warning: {unmatched:,} images have no matching "
            "visual taxonomy record."
        )

    return out

# Load metadata =================================================
def load_page_metadata(start_date=None, end_date=None):
    """
    Load and flatten all image records from metadata/per_page/*.json.
    For start_date and end_date if specified.

    Each JSON file contains multiple crop records corresponding to
    a single newspaper page.
    """
    records = []
    json_files = sorted(METADATA_DIR.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in {METADATA_DIR}"
        )
    date_re = re.compile(r"^(\d{4}-\d{2}-\d{2})_")
    selected = []
    start = pd.Timestamp(start_date) if start_date else None
    end = pd.Timestamp(end_date) if end_date else None
    for path in json_files:
        match = date_re.match(path.name)
        if not match:
            continue
        file_date = pd.Timestamp(match.group(1))
        if start is not None and file_date < start:
            continue
        if end is not None and file_date > end:
            continue
        selected.append(path)
    print(
        f"Loading metadata from {len(selected):,} JSON files..."
        f"(out of {len(json_files):,})")

    if not selected:
        raise ValueError(
            "No JSON files found within date range."
        )

    records = []
    for json_path in tqdm(selected, desc="Loading page metadata"):
        with json_path.open("r", encoding="utf-8") as f:
            page_records = json.load(f)
        if isinstance(page_records, dict):
            page_records = page_records.get("images", [])
        for record in page_records:
            row = dict(record)
            if not row.get("crop_filename"):
                continue
            row["image_path"] = str(
                CROPS_DIR / row["crop_filename"]
            )
            records.append(row)

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No image records found.")
    df["publication_date"] = pd.to_datetime(
        df["publication_date"],
        errors="coerce",
    )
    df = df.dropna(
        subset=["publication_date"]
    ).reset_index(drop=True)

    df = attach_visual_taxonomy(df)

    print(f"Loaded {len(df):,} image records.")

    return df

# Surprisal path helper ===========================================
def get_surprisal_path(level):
    """
    return correct running_dist_*.csv for the arg specified --surprisal-level
    """
    path = SURPRISAL_PATHS[level]
    if not path.exists():
        raise FileNotFoundError(
            f"Surprisal (running_dist) file for level '{level}' not found: {path}"
        )
    return path

# Load embeddings =================================================
def load_embeddings(start_date=None, end_date=None):
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(EMBEDDINGS_PATH)
    if not EMBEDDINGS_META_PATH.exists():
        raise FileNotFoundError(EMBEDDINGS_META_PATH)

    metadata = pd.read_csv(EMBEDDINGS_META_PATH)
    metadata["publication_date"] = pd.to_datetime(
        metadata["publication_date"],
        errors="coerce",
    )
    original_count = len(metadata)
    metadata["_row_id"] = np.arange(len(metadata))
    if start_date:
        metadata = metadata[
            metadata["publication_date"] >= pd.Timestamp(start_date)
        ]
    if end_date:
        metadata = metadata[
            metadata["publication_date"] <= pd.Timestamp(end_date)
        ]
    print(
        f"{len(metadata):,} embedding records identified"
        f"(out of {original_count:,})")
    if metadata.empty:
        raise ValueError(
            "No embedding records found within date range."
        )

    embeddings = np.load(EMBEDDINGS_PATH, mmap_mode="r")
    selected_rows = metadata["_row_id"].to_numpy(dtype=int)
    selected_embeddings = np.asarray(embeddings[selected_rows], dtype=np.float32)

    if len(selected_embeddings) != len(metadata):
        raise ValueError(
            "Embedding and metadata row counts do not match."
        )

    if "image_path" not in metadata.columns:
        metadata["image_path"] = metadata["crop_filename"].map(
            lambda p: str(CROPS_DIR / p)
        )

    metadata = attach_visual_taxonomy(metadata)

    print(
        f"Loaded {len(selected_embeddings):,} embeddings "
        f"with shape {selected_embeddings.shape}."
    )

    return selected_embeddings, metadata

# Filtering =================================================
SOURCE_CATEGORY = {
    "advertisement": "Advertisement",
    "comics_cartoon": "Comics/Cartoon",
    "editorial_cartoon": "Editorial Cartoon",
    "illustration_photograph": "Illustration/Photograph",
    "photograph": "Photograph",
    "map": "Map",
}


def filter_metadata(
    df,
    category=None,
    publisher=None,
    lccn=None,
    start_date=None,
    end_date=None,
):
    """
    Filter image records and optionally restrict the number of images.

    The returned DataFrame retains its original index so that the same
    rows can be selected from the embedding matrix.
    """

    out = df.copy()

    if category:
        out = out[
            out["visual_category"].astype(str).str.casefold()
            == category.casefold()
        ]

    if publisher:
        out = out[
            out["publisher"].astype(str).str.casefold()
            == publisher.casefold()
        ]

    if lccn:
        out = out[
            out["lccn"].astype(str) == lccn
        ]

    dates = pd.to_datetime(
        out["publication_date"],
        errors="coerce",
    )

    if start_date:
        out = out[dates >= pd.Timestamp(start_date)]

    if end_date:
        dates = pd.to_datetime(
            out["publication_date"],
            errors="coerce",
        )
        out = out[dates <= pd.Timestamp(end_date)]

    return out


# Run image repetition =================================================
def run_repetition(args):
    if args.rep == "pixel":
        metadata = load_page_metadata(
            start_date=args.start_date,
            end_date=args.end_date
        )
        metadata["_row_id"] = np.arange(len(metadata))

        selected = filter_metadata(
            metadata,
            category=args.category,
            publisher=args.publisher,
            lccn=args.lccn,
        )
        selected = selected.reset_index(drop=True)

        print(
            f"Running pixel matching on "
            f"{len(selected):,} images..."
        )

        results, pairs = identify_repeated_images_pixel(
            selected,
            image_path_col="image_path",
            threshold=args.pixel_threshold,
        )

        id_col = "pixel_image_id"

    elif args.rep == "embed":
        embeddings, metadata = load_embeddings(
            start_date=args.start_date,
            end_date=args.end_date            
        )
        metadata["_row_id"] = np.arange(len(metadata))
        selected = filter_metadata(
            metadata,
            category=args.category,
            publisher=args.publisher,
            lccn=args.lccn,
        )
        selected_rows = selected["_row_id"].to_numpy(dtype=int)
        selected_embeddings = embeddings[selected_rows]
        selected = selected.drop(columns=["_row_id"]).reset_index(drop=True)

        print(
            f"Running embedding matching on "
            f"{len(selected):,} images..."
        )

        results, pairs = identify_repeated_images_embeddings(
            selected,
            selected_embeddings,
            threshold=args.embedding_threshold,
            candidate_neighbours=args.candidate_neighbours,
        )

        id_col = "embedding_image_id"

    else:
        raise ValueError("Unknown repetition method.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = OUTPUT_DIR / f"repetition_{args.rep}.csv"
    pairs_path = OUTPUT_DIR / f"repetition_{args.rep}_pairs.csv"

    results.to_csv(results_path, index=False)
    pairs.to_csv(pairs_path, index=False)

    print(f"Saved repetition results: {results_path}")
    print(f"Saved matched pairs: {pairs_path}")

    return results, id_col


# Circulation ===================================================
def load_image_ids(args):
    if args.image_ids:
        path = Path(args.image_ids)
    else:
        # Default to the previous pixel matching output.
        path = OUTPUT_DIR / "repetition_pixel.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Image ID file not found: {path}. "
            "Run --rep first or specify --image-ids."
        )

    df = pd.read_csv(path)

    # Accept either pixel or embedding IDs.
    if "pixel_image_id" in df.columns:
        df["image_id"] = df["pixel_image_id"]

    elif "embedding_image_id" in df.columns:
        df["image_id"] = df["embedding_image_id"]

    elif "image_id" not in df.columns:
        raise ValueError(
            "Input file must contain pixel_image_id, "
            "embedding_image_id or image_id."
        )

    return df


def run_circulation(args, appearance_data=None):
    if appearance_data is None:
        df = load_image_ids(args)
    else:
        df = appearance_data.copy()

    if args.circ == "issue":
        circulation = compute_issue_circulation(
            df,
            image_id_col="image_id",
            issue_col=args.issue_col,
            publisher_col=args.publisher_id_col,
            date_col="publication_date",
        )
        circulation_col = "issue_circulation"

    elif args.circ == "publisher":
        circulation = compute_publisher_circulation(
            df,
            image_id_col="image_id",
            publisher_col=args.publisher_id_col,
        )
        circulation_col = "publisher_circulation"

    elif args.circ == "time":
        circulation = compute_temporal_circulation(
            df,
            image_id_col="image_id",
            date_col="publication_date",
            frequency=args.time_frequency,
        )
        circulation_col = "temporal_circulation"

    else:
        raise ValueError("Unknown circulation method.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / f"circulation_{args.circ}.csv"

    circulation.to_csv(
        output_path,
        index=False,
    )

    print(f"Saved circulation results: {output_path}")

    return df, circulation, circulation_col


# Run circulation regression =================================================
def run_regression(
    args,
    appearance_data,
    circulation,
    circulation_col,
):
    if appearance_data is None:
        surprisal_path = get_surprisal_path(args.surprisal_level)
        print(f"Loading surprisal data from: {surprisal_path}")
        appearance_data = pd.read_csv(surprisal_path)

    appearance_data = add_control_features(appearance_data)

    merged, correlations, models = correlation_and_regression(
        metadata=appearance_data,
        circulation_table=circulation,
        circulation_col=circulation_col,
        image_id_col="image_id",
        surprisal_cols=tuple(args.surprisal_cols),
        control_cols=tuple(args.control_cols),
        aggregation=args.regression_aggregation,
        exclude_categories=tuple(args.exclude_categories) + (
            DEFAULT_EXCLUDED_CATEGORIES
            if args.exclude_recurring_formats else ()
        ),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True,)

    merged.to_csv(
        OUTPUT_DIR / "circulation_regression_data.csv",
        index=False,
    )
    correlations.to_csv(
        OUTPUT_DIR / "circulation_correlations.csv",
        index=False,
    )
    summary_path = (
        OUTPUT_DIR / "circulation_regression_summaries.txt"
    )

    with summary_path.open("w", encoding="utf-8") as f:
        for name, model in models.items():
            f.write(f"\n\n===== {name} =====\n")
            f.write(model.summary().as_text())

    print("\nCorrelation results:")
    print(correlations.to_string(index=False))

    print(f"\nSaved regression summaries: {summary_path}")


# Argument parser =======================================================
def build_parser():

    parser = argparse.ArgumentParser(
        description="Image repetition and circulation pipeline."
        )

    # Pipeline stages
    parser.add_argument(
        "--rep",
        choices=["pixel", "embed"],
        help="Image repetition detection method: pixel, embed",
    )

    parser.add_argument(
        "--circ",
        choices=["issue", "publisher", "time"],
        help="Circulation calculation method: issue, publisher, time",
    )

    parser.add_argument(
        "--circreg",
        action="store_true",
        help="Run correlation and regression.",
    )

    # Image selection
    parser.add_argument("--category")
    parser.add_argument("--publisher")
    parser.add_argument("--lccn")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")

    # Image repetition params
    parser.add_argument(
        "--pixel-threshold",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--embedding-threshold",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--candidate-neighbours",
        type=int,
        default=30,
    )

    # Circulation params
    parser.add_argument(
        "--image-ids",
        type=str,
        help="CSV containing image IDs and appearance metadata.",
    )
    parser.add_argument(
        "--issue-col",
        default=None,
        help="Optional source issue identifier column.",
    )
    parser.add_argument(
        "--publisher-id-col",
        default="lccn",
    )
    parser.add_argument(
        "--time-frequency",
        choices=["D", "W", "M"],
        default="W",
    )

    # Circulation-Regression params
    parser.add_argument(
        "--surprisal-level",
        choices=["all", "category", "publisher"],
        default="all",
        help="Which surprisal (running distribution) set to use for regression."
    )
    parser.add_argument(
        "--surprisal-cols",
        nargs="+",
        default=[
            "kde_full_3d",
            "kde_knn10_3d",
            "kde_knn1_3d",

            "kde_full_7d",
            "kde_knn10_7d",
            "kde_knn1_7d",

            "kde_full_30d",
            "kde_knn10_30d",
            "kde_knn1_30d",

            "softmax_full_3d",
            "softmax_knn10_3d",

            "softmax_full_7d",
            "softmax_knn10_7d",

            "softmax_full_30d",
            "softmax_knn10_30d",

            ],
    )
    parser.add_argument(
        "--control-cols",
        nargs="*",
        default=[
            "visual_category",
            "log_area",
            "front_page",
            "y_position",
            "publisher_grouped",
            "month",
        ],
        help=(
            "Control variables taken from each image's first appearance. "
            "Pass the flag with no values to run without controls."
        ),
    )
    parser.add_argument(
        "--exclude-categories",
        nargs="*",
        default=[],
        help=(
            "visual_category values left out of the regression; all are kept "
            "by default. Use --exclude-recurring-formats for the usual set."
        ),
    )
    parser.add_argument(
        "--exclude-recurring-formats",
        action="store_true",
        help=(
            "Leave out the recurring layout categories: "
            + ", ".join(DEFAULT_EXCLUDED_CATEGORIES)
        ),
    )
    parser.add_argument(
        "--regression-aggregation",
        choices=["first", "mean"],
        default="first",
    )

    return parser


# Main ============================================================
def main():

    parser = build_parser()
    args = parser.parse_args()

    if not any([args.rep, args.circ, args.circreg]):
        parser.error(
            "Specify at least one of --rep, --circ or --circreg."
        )

    if args.circreg and not args.circ:
        parser.error(
            "--circreg requires --circ to specify the outcome."
        )

    if args.circreg and not args.rep and not args.image_ids:
        parser.error(
            "For regression, provide --image-ids with image IDs, "
            "or run --rep in the same command."
        )

    repetition_results = None
    repetition_id_col = None

    # 1. Repetition detection
    if args.rep:
        repetition_results, repetition_id_col = run_repetition(args)

    # 2. Circulation
    if args.circ:
        if repetition_results is not None:
            appearance_data = repetition_results.copy()
            appearance_data["image_id"] = (
                appearance_data[repetition_id_col]
            )
            # The selected repetition results are the appearance-level input.
            df, circulation, circulation_col = run_circulation(
                args,
                appearance_data=appearance_data,
            )

        else:
            df, circulation, circulation_col = run_circulation(args)

    else:
        df = None
        circulation = None
        circulation_col = None

    # 3. Regression
    if args.circreg:
        surprisal_path = get_surprisal_path(args.surprisal_level)
        print(f"Loading surprisal data from: {surprisal_path}")
        surprisal = pd.read_csv(surprisal_path)
        
        # Merge repetition IDs into the appearance-level surprisal table.
        if repetition_results is not None:
            if "crop_filename" not in surprisal.columns:
                raise ValueError(
                    "Surprisal file must contain crop_filename "
                    "to merge the repetition IDs."
                )
            id_lookup = repetition_results[
                ["crop_filename", repetition_id_col]
            ].drop_duplicates("crop_filename")
            surprisal = surprisal.merge(
                id_lookup,
                on="crop_filename",
                how="inner",
            )
            surprisal["image_id"] = surprisal[
                repetition_id_col
            ]

        else:
            id_data = load_image_ids(args)
            if "crop_filename" not in id_data.columns:
                raise ValueError(
                    "Image ID file must contain crop_filename "
                    "to merge with the surprisal file."
                )
            id_col = (
                "pixel_image_id"
                if "pixel_image_id" in id_data.columns
                else "embedding_image_id"
                if "embedding_image_id" in id_data.columns
                else "image_id"
            )
            id_lookup = id_data[
                ["crop_filename", id_col]
            ].drop_duplicates("crop_filename")
            surprisal = surprisal.merge(
                id_lookup,
                on="crop_filename",
                how="inner",
            )
            surprisal["image_id"] = surprisal[id_col]

        # Use the circulation output generated in this run.
        run_regression(
            args,
            appearance_data=surprisal,
            circulation=circulation,
            circulation_col=circulation_col,
        )


if __name__ == "__main__":
    main()
