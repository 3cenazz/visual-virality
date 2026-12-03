#!/usr/bin/env python3
"""
Cluster newspaper image embeddings using PCA, UMAP, and HDBSCAN.

Inputs:
    dataset/embeddings/embeddings_resnet18.npy
    dataset/embeddings/embeddings_resnet18_meta.csv

Outputs:
    dataset/clustering/<experiment-name>/

Original embeddings, metadata, and image crops are read-only.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap

from sklearn.decomposition import PCA

DATA_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cluster image embeddings using PCA, UMAP, and HDBSCAN."
    )

    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DATA_ROOT / "dataset/embeddings/embeddings_resnet18.npy",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DATA_ROOT / "dataset/embeddings/embeddings_resnet18_meta.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_ROOT / "dataset/clustering/resnet18_pca50_umap30_hdbscan",
    )

    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--umap-components", type=int, default=10)
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--min-dist", type=float, default=0.0)
    parser.add_argument("--umap-metric", type=str, default="cosine")

    parser.add_argument("--min-cluster-size", type=int, default=100)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--cluster-selection-method", choices=["eom", "leaf"], default="eom")

    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def validate_inputs(embeddings_path, metadata_path):
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    embeddings = np.load(embeddings_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")

    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Row mismatch: {len(embeddings)} embeddings and "
            f"{len(metadata)} metadata rows."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    if "category" not in metadata.columns:
        raise ValueError("Metadata must contain a 'category' column.")

    if "crop_filename" not in metadata.columns:
        raise ValueError("Metadata must contain a 'crop_filename' column.")

    return embeddings, metadata


def main():
    args = parse_args()

    if args.pca_components <= 0 or args.pca_components > min(512, 9604):
        raise ValueError("Invalid number of PCA components.")

    if args.umap_components <= 0:
        raise ValueError("--umap-components must be positive.")

    if args.n_neighbors < 2:
        raise ValueError("--n-neighbors must be at least 2.")

    if args.min_cluster_size < 2:
        raise ValueError("--min-cluster-size must be at least 2.")

    if args.min_samples < 1:
        raise ValueError("--min-samples must be at least 1.")

    if not 0 <= args.min_dist <= 1:
        raise ValueError("--min-dist must be between 0 and 1.")

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {args.output_dir}\n"
                "Choose another --output-dir or use --overwrite to replace it."
            )
        raise NotImplementedError(
            "--overwrite is intentionally disabled for safety. "
            "Choose a new output directory instead."
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)

    print("\nLoading embeddings and metadata...")
    X, metadata = validate_inputs(args.embeddings, args.metadata)

    print(f"Images: {len(metadata):,}")
    print(f"Embedding dimensions: {X.shape[1]}")

    # PCA
    print(f"\nRunning PCA ({X.shape[1]} -> {args.pca_components})...")
    pca = PCA(
        n_components=args.pca_components,
        random_state=args.random_state,
    )
    X_pca = pca.fit_transform(X)

    np.save(args.output_dir / "pca_reduced.npy", X_pca)

    explained_variance = float(pca.explained_variance_ratio_.sum())
    print(f"Explained variance: {explained_variance:.4f}")

    # UMAP
    print(
        f"\nRunning UMAP "
        f"(neighbors={args.n_neighbors}, dimensions={args.umap_components})..."
    )
    reducer = umap.UMAP(
        n_components=args.umap_components,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric=args.umap_metric,
        random_state=args.random_state,
    )
    X_umap = reducer.fit_transform(X_pca)

    np.save(args.output_dir / "umap_reduced.npy", X_umap)

    # HDBSCAN
    print(
        f"\nRunning HDBSCAN "
        f"(min_cluster_size={args.min_cluster_size}, "
        f"min_samples={args.min_samples})..."
    )
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        metric="euclidean",
        cluster_selection_method=args.cluster_selection_method,
        prediction_data=True,
    )

    labels = clusterer.fit_predict(X_umap)

    # Results table
    results = metadata.copy()
    results["cluster"] = labels
    results["membership_probability"] = clusterer.probabilities_
    results["outlier_score"] = clusterer.outlier_scores_

    results.to_csv(args.output_dir / "clustered_embeddings.csv", index=False)
    np.save(args.output_dir / "cluster_labels.npy", labels)

    # Cluster sizes
    cluster_sizes = (
        results["cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("cluster")
        .reset_index(name="image_count")
    )
    cluster_sizes.to_csv(args.output_dir / "cluster_sizes.csv", index=False)

    # Category composition
    composition = pd.crosstab(
        results["cluster"],
        results["category"],
    )
    composition.to_csv(args.output_dir / "cluster_category_composition.csv")

    # Configuration and summary
    n_clusters = len(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "embeddings": str(args.embeddings),
        "metadata": str(args.metadata),
        "number_of_images": len(metadata),
        "embedding_dimensions": int(X.shape[1]),
        "pca_components": args.pca_components,
        "pca_explained_variance_ratio_sum": explained_variance,
        "umap_components": args.umap_components,
        "umap_n_neighbors": args.n_neighbors,
        "umap_min_dist": args.min_dist,
        "umap_metric": args.umap_metric,
        "hdbscan_min_cluster_size": args.min_cluster_size,
        "hdbscan_min_samples": args.min_samples,
        "hdbscan_metric": "euclidean",
        "cluster_selection_method": args.cluster_selection_method,
        "random_state": args.random_state,
        "number_of_clusters_excluding_noise": n_clusters,
        "noise_images": noise_count,
        "noise_percentage": round(noise_count / len(labels) * 100, 2),
    }

    with open(args.output_dir / "experiment_config.json", "w") as f:
        json.dump(config, f, indent=4)

    print("\n" + "=" * 50)
    print("CLUSTERING SUMMARY")
    print("=" * 50)
    print(f"Images processed: {len(labels):,}")
    print(f"Number of clusters: {n_clusters}")
    print(f"Noise images: {noise_count:,} ({noise_count / len(labels) * 100:.2f}%)")

    print("\nCluster sizes:")
    print(cluster_sizes.to_string(index=False))

    print("\nCategory composition:")
    print(composition.to_string())

    print(f"\nResults saved to: {args.output_dir}")
    print("Original embeddings, metadata, and crops were not modified.")


if __name__ == "__main__":
    main()
