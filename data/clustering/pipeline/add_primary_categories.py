from pathlib import Path
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    DATA_ROOT
    / "dataset/clustering/resnet18_pca50_umap30_hdbscan"
    / "final_visual_taxonomy.csv"
)

df = pd.read_csv(CSV_PATH)

PRIMARY_CATEGORIES = {
    -1: "Original Noise",
    0: "Newspaper Headers and Banners",
    1: "Multi-panel Comics",
    2: "Portrait-based Editorial Layouts",
    3: "Single-panel Gag Cartoons",
    4: "Individual Portraits",
    5: "Photographic and Editorial Images",
    6: "Informational Graphics and Reference Materials",
    7: "Fashion and Apparel Illustrations",
}

df["primary_visual_category"] = (
    df["original_cluster"]
    .map(PRIMARY_CATEGORIES)
)

if df["primary_visual_category"].isna().any():
    raise ValueError("Some original clusters have no primary category.")

# Put primary category next to original cluster
columns = list(df.columns)
columns.remove("primary_visual_category")
insert_at = columns.index("original_cluster") + 1
columns.insert(insert_at, "primary_visual_category")

df = df[columns]

df.to_csv(CSV_PATH, index=False)

print("Primary categories added successfully.")
print(f"Total images: {len(df)}")

print("\nPrimary category counts:")
print(df["primary_visual_category"].value_counts().to_string())

print("\nSubcluster noise retains its primary category:")
print(
    df[df["visual_category"] == "Unassigned - Subcluster Noise"]
    ["primary_visual_category"]
    .value_counts()
    .to_string()
)
