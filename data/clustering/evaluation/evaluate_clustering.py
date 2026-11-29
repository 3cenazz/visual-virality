import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = DATA_ROOT / "dataset/clustering/resnet18_pca50_umap30_hdbscan"

CSV_PATH = RESULTS_DIR / "clustered_embeddings.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

# Remove rows without ground-truth categories or cluster labels
df = df.dropna(subset=["category", "cluster"]).copy()

true_labels = df["category"].astype(str)
pred_labels = df["cluster"].astype(int)

# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(y_true, y_pred, description):

    results = {
        "evaluation": description,
        "images_evaluated": len(y_true),
        "clusters_found": len(set(y_pred)),
        "homogeneity": homogeneity_score(y_true, y_pred),
        "completeness": completeness_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "ARI": adjusted_rand_score(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
    }

    return results

# --------------------------------------------------
# 1. EVALUATION INCLUDING NOISE
# --------------------------------------------------

results_all = evaluate(
    true_labels,
    pred_labels,
    "Including noise (-1)"
)

# --------------------------------------------------
# 2. EVALUATION EXCLUDING NOISE
# --------------------------------------------------

non_noise_mask = pred_labels != -1

results_no_noise = evaluate(
    true_labels[non_noise_mask],
    pred_labels[non_noise_mask],
    "Excluding noise (-1)"
)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame([
    results_all,
    results_no_noise
])

print("\n" + "=" * 65)
print("CLUSTERING EVALUATION")
print("=" * 65)

print(results_df.to_string(index=False))

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_path = RESULTS_DIR / "clustering_evaluation_metrics.csv"

results_df.to_csv(output_path, index=False)

print("\nMetrics saved to:")
print(output_path)

# --------------------------------------------------
# CATEGORY x CLUSTER CROSS-TABULATION
# --------------------------------------------------

composition = pd.crosstab(
    df["cluster"],
    df["category"]
)

composition_path = RESULTS_DIR / "evaluation_category_cluster_table.csv"

composition.to_csv(composition_path)

print("\nCategory x Cluster table saved to:")
print(composition_path)

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)

