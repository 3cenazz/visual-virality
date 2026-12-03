from pathlib import Path
import numpy as np
import pandas as pd

from analysis.config import (
    EMBEDDINGS_RESNET18_DIR,
    EMBEDDINGS_CLIP_DIR,
    DATASET_DIR,
    CLUSTER_RESNET18_DIR,
    CLUSTER_CLIP_DIR
)
from analysis.running_dist import compute_running_dist

EMBEDDINGS_RESNET18_PATH = EMBEDDINGS_RESNET18_DIR / "embeddings_resnet18.npy"
METADATA_RESNET18_PATH = EMBEDDINGS_RESNET18_DIR / "embeddings_resnet18_meta.csv"
TAXONOMY_RESNET18_PATH = CLUSTER_RESNET18_DIR / "final_visual_taxonomy.csv"

EMBEDDINGS_CLIP_PATH = EMBEDDINGS_CLIP_DIR / "embeddings_clip.npy"
METADATA_CLIP_PATH = EMBEDDINGS_CLIP_DIR / "embeddings_clip_meta.csv"
TAXONOMY_CLIP_PATH = CLUSTER_CLIP_DIR / "final_visual_taxonomy.csv"

OUT_DIR = DATASET_DIR / "surprisal"

def attach_visual_taxonomy(metadata, taxonomy_path):
    if "crop_filename" not in metadata.columns:
        raise ValueError("Cannot attach visual taxonomy: crop_filename is missing.")
    taxonomy = pd.read_csv(taxonomy_path)

    if taxonomy["crop_filename"].duplicated().any():
        raise ValueError("Duplicate crop_filename values in visual taxonomy.")
    taxonomy = taxonomy.set_index("crop_filename")

    out = metadata.copy()

    # use taxonomy file as reference for categories
    out = out.drop(columns=["visual_category"], errors="ignore")
    out["visual_category"] = out["crop_filename"].map(taxonomy["visual_category"])

    unmatched = out["visual_category"].isna().sum()

    if unmatched:
        print(
            f"Warning: {unmatched:,} images have no matching "
            "visual taxonomy record."
        )

    return out

def run_pipeline(embeddings_path, metadata_path, taxonomy_path, output_dir, embedding_name):
    print("\n" + "=" * 30)
    print(f"Computing running distributions: {embedding_name}")
    embeddings = np.load(embeddings_path)
    metadata = pd.read_csv(metadata_path)
    metadata = attach_visual_taxonomy(metadata, taxonomy_path)
    configs = {
        "all": None,
        "category": "visual_category",
        "publisher": "publisher"
    }

    for name, group_by in configs.items():
        print(f"\nComputing {name} running distribution")
        scores = compute_running_dist(
            embeddings,
            metadata,
            window_days=(3, 7, 30),
            k_neighbours=10,
            min_history=5,
            group_by=group_by,
        )
        output_path = output_dir / f"running_dist_{name}_{embedding_name}.csv"
        scores.to_csv(output_path, index=False)
        print(f"Saved running distribution ({name}): {output_path}")
    print(f"Saved: {embedding_name}")

def main():
    # resnet18
    run_pipeline(
        embeddings_path=EMBEDDINGS_RESNET18_PATH,
        metadata_path=METADATA_RESNET18_PATH,
        taxonomy_path=TAXONOMY_RESNET18_PATH,
        output_dir=OUT_DIR,
        embedding_name="resnet18"
    )
    # CLIP
    run_pipeline(
        embeddings_path=EMBEDDINGS_CLIP_PATH,
        metadata_path=METADATA_CLIP_PATH,
        taxonomy_path=TAXONOMY_CLIP_PATH,
        output_dir=OUT_DIR,
        embedding_name="clip"
    )

if __name__ == "__main__":
    main()
