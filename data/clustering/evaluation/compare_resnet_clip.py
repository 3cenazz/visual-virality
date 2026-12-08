#!/usr/bin/env python3
"""
Compare the ResNet-18 and CLIP baseline clusterings (same PCA/UMAP/HDBSCAN settings).

Inputs (per run):
    dataset/clustering/<run>/umap_reduced.npy
    dataset/clustering/<run>/cluster_labels.npy
    dataset/clustering/<run>/clustered_embeddings.csv
    dataset/clustering/<run>/experiment_config.json

Output:
    dataset/clustering/clip_pca50_umap30_hdbscan/resnet_vs_clip_metrics.csv

Internal metrics are computed in the 10-dimensional UMAP space, external metrics
against the Newspaper Navigator category. Both exclude noise (-1).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    silhouette_score,
    v_measure_score,
)

DATA_ROOT = Path(__file__).resolve().parents[2]
CLUSTERING_DIR = DATA_ROOT / "dataset/clustering"

RUNS = {
    "ResNet-18": "resnet18_pca50_umap30_hdbscan",
    "CLIP ViT-B/32": "clip_pca50_umap30_hdbscan",
}

OUTPUT_PATH = CLUSTERING_DIR / "clip_pca50_umap30_hdbscan" / "resnet_vs_clip_metrics.csv"


def evaluate(run_dir):
    X = np.load(run_dir / "umap_reduced.npy")
    labels = np.load(run_dir / "cluster_labels.npy")
    meta = pd.read_csv(run_dir / "clustered_embeddings.csv")
    config = json.loads((run_dir / "experiment_config.json").read_text())

    mask = labels != -1
    y_pred = labels[mask]
    y_true = meta.loc[mask, "category"].astype(str)

    return {
        "images": len(labels),
        "clusters_excluding_noise": config["number_of_clusters_excluding_noise"],
        "noise_images": config["noise_images"],
        "noise_percentage": config["noise_percentage"],
        "pca_explained_variance": round(config["pca_explained_variance_ratio_sum"], 4),
        "silhouette": silhouette_score(X[mask], y_pred),
        "davies_bouldin": davies_bouldin_score(X[mask], y_pred),
        "calinski_harabasz": calinski_harabasz_score(X[mask], y_pred),
        "homogeneity": homogeneity_score(y_true, y_pred),
        "completeness": completeness_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "ARI": adjusted_rand_score(y_true, y_pred),
    }


def main():
    rows = []
    for name, folder in RUNS.items():
        print(f"Evaluating {name} ...")
        rows.append({"model": name, **evaluate(CLUSTERING_DIR / folder)})

    results = pd.DataFrame(rows).round(4)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\n" + results.set_index("model").T.to_string())
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
