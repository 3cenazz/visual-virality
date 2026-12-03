# Image Clustering with CLIP Embeddings

This document describes the CLIP variant of the image clustering. It repeats the
ResNet-18 baseline described in [`README.md`](README.md) with CLIP embeddings
instead, keeping every other setting the same, so the two runs can be compared
directly.

The ResNet-18 taxonomy (steps 4 and 5 in `README.md`) refines two mixed
clusters by subclustering. The 22 CLIP clusters are already fine-grained, so
the CLIP taxonomy goes the other way: related clusters are merged into 13
visual categories under 5 primary categories (step 4 below).

Generated embeddings, clustering labels, and evaluation outputs are stored
separately under `data/dataset/` (the shared OneDrive dataset folder), not in
this repository.

## Methodology

### 1. Image Embeddings

- Model: CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), image encoder
- Embedding dimensionality: 512, L2-normalised
- Images: the same 9,604 crops as the ResNet-18 run (advertisements excluded),
  in the same row order, so row *i* is the same image in both embedding files
- Metadata: the updated per-page metadata including `publisher`, `lccn`,
  `publisher_candidates` and `publisher_match_status`

Script: `pipeline/compute_embeddings.py`

```bash
python3 clustering/pipeline/compute_embeddings.py \
    --meta dataset/embeddings/metadata_all.json --crops-dir dataset/images \
    --out-dir dataset/embeddings_clip --model clip --exclude Advertisement
```

With `transformers` 5, `get_image_features` returns a model output instead of a
tensor. The script now takes its `pooler_output`, which is the projected CLIP
image embedding (checked against `visual_projection(vision_model(x).pooler_output)`).

### 2. Dimensionality Reduction

Identical to the ResNet-18 baseline:

- PCA: 512 to 50 dimensions (explained variance 0.629; ResNet-18: 0.687)
- UMAP: 10 dimensions, `n_neighbors` 30, `min_dist` 0.0, cosine metric
- `random_state` 42

### 3. Clustering

Identical to the ResNet-18 baseline:

- Algorithm: HDBSCAN
- `min_cluster_size`: 100
- `min_samples`: 5
- Cluster selection: `eom`

Script: `pipeline/cluster_embeddings.py` (unchanged, run with CLIP inputs)

```bash
python3 clustering/pipeline/cluster_embeddings.py \
    --embeddings dataset/embeddings_clip/embeddings_clip.npy \
    --metadata dataset/embeddings_clip/embeddings_clip_meta.csv \
    --output-dir dataset/clustering/clip_pca50_umap30_hdbscan
```

The CLIP clustering produced 22 clusters and a noise group of 1,429 images
(14.88%).

### 4. Final Visual Taxonomy

The 22 clusters were merged into 13 visual categories, to keep the taxonomy at
a size comparable to the ResNet-18 one (14 categories).

Simply raising `min_cluster_size` was tested first (HDBSCAN on the same UMAP
space): with 200 it gives 12 clusters, but six small, visually coherent
clusters (crosswords, Spanish comic strips, section headers, maps, column
headers, children's drawings; 733 images in total) fall into noise. The larger
clusters it forms are exact unions of the baseline clusters, so the baseline
clusters were merged instead:

- Merges HDBSCAN itself makes at `min_cluster_size` 200: 7+8, 11+12, 13+14, 18+19
- Closest pair of cluster centroids in UMAP space: 15+17
- Merges based on the contact sheets: 1+6 (comics), 16 joins the cartoons,
  3+4+5 (recurring page furniture)

| Primary category | Visual category | CLIP clusters | Images |
|---|---|---|---|
| Puzzles and Comics | Crossword and Word Puzzles | 0 | 124 |
| | Comic Strips and Comic Pages | 1, 6 | 755 |
| | Editorial, Gag and Children's Cartoons | 7, 8, 16 | 637 |
| Portraits | Male Portraits | 2 | 990 |
| | Female Portraits | 20 | 395 |
| | Portrait-based Article Layouts | 9 | 334 |
| Press Photographs | Group, Event and Sports Photographs | 11, 12 | 1,809 |
| | Buildings, Scenes and Real Estate | 13, 14 | 729 |
| | Women's Full-figure and Fashion Photographs | 21 | 317 |
| Advertising | Department Store Fashion Ads | 10 | 623 |
| | Isolated Products and Fashion Figures | 18, 19 | 389 |
| | Household, Food and Cosmetics Ads | 15, 17 | 699 |
| Layout Elements | Headers, Banners and Maps | 3, 4, 5 | 374 |
| Original Noise | Unassigned - Original Noise | -1 | 1,429 |

Because nothing is subclustered, no images become unassigned in this step:
coverage stays at 85.12% (8,175 images), compared with 74.63% for the ResNet-18
taxonomy.

Script: `pipeline/create_final_taxonomy_clip.py` (replaces
`create_final_taxonomy.py` and `add_primary_categories.py` for CLIP and writes
the same columns)

## Evaluation

Scripts:

- `evaluation/evaluate_clustering_clip.py`: external metrics against the
  Newspaper Navigator category (same as `evaluate_clustering.py`, pointed at
  the CLIP run)
- `evaluation/compare_resnet_clip.py`: internal and external metrics for both
  runs side by side, written to `resnet_vs_clip_metrics.csv`
- `evaluation/evaluate_final_taxonomy_clip.py`: internal metrics for the 22
  clusters and the 13-category taxonomy (same as `evaluate_final_taxonomy.py`)

### ResNet-18 vs. CLIP

Same settings, same 9,604 images. Metrics exclude noise; internal metrics are
computed in the 10-dimensional UMAP space.

| Metric | ResNet-18 | CLIP |
|---|---|---|
| Clusters (excluding noise) | 8 | 22 |
| Noise | 1,046 (10.89%) | 1,429 (14.88%) |
| Silhouette ↑ | 0.360 | 0.581 |
| Davies–Bouldin ↓ | 0.572 | 0.518 |
| Calinski–Harabasz ↑ | 7,096 | 19,404 |
| Homogeneity ↑ | 0.505 | 0.592 |
| Completeness ↑ | 0.339 | 0.232 |
| V-measure ↑ | 0.406 | 0.333 |
| ARI ↑ | 0.462 | 0.161 |

CLIP produces nearly three times as many clusters, which are more clearly
separated (higher Silhouette and Calinski–Harabasz, lower Davies–Bouldin) and
purer with respect to the original categories (higher homogeneity). Each
original category is, however, split across several CLIP clusters, which lowers
completeness and ARI. This reflects that CLIP groups images by depicted content
(portraits of men vs. women, food vs. furniture ads, sports) rather than
reproducing the five coarse detector categories.

As in the ResNet-18 evaluation, the internal metrics measure geometric
separation in UMAP space and do not by themselves establish semantic
coherence; they are complemented by visual inspection below. The comparison is
also not adjusted for the different number of clusters.

### Taxonomy Evaluation

Internal metrics in the 10-dimensional UMAP space, on the 8,175 assigned images
(silhouette on a sample of 5,000, as in the ResNet-18 evaluation):

| | CLIP, 22 clusters | CLIP taxonomy, 13 categories | ResNet-18 taxonomy, 14 categories |
|---|---|---|---|
| Coverage | 85.12% | 85.12% | 74.63% |
| Silhouette ↑ | 0.582 | 0.527 | 0.510 |
| Davies–Bouldin ↓ | 0.518 | 0.716 | 0.587 |
| Calinski–Harabasz ↑ | 19,404 | 15,988 | 17,670 |

Merging costs some separation, as expected, since merged clusters are not
compact in UMAP space. The 13-category CLIP taxonomy still has a slightly
higher silhouette than the ResNet-18 taxonomy and covers about 1,000 more
images. The ResNet-18 figures come from its own README and UMAP space, so this
is an indication rather than a strict comparison.

## Visual Inspection

Contact sheets with 30 random images per cluster (seed 42) were generated with
`visualization/generate_sample_contact_sheets_clip.py`. Based on these sheets,
the clusters were described as follows. Descriptions are based on samples, not
on every image in a cluster. `cluster_descriptions.csv` describes the 13
taxonomy categories and lists the clusters each one includes.

| Cluster | Images | Description |
|---|---|---|
| **Puzzles and comics** | | |
| 0 | 124 | Crossword puzzles, mostly Spanish "Crucigrama", plus word-search puzzles |
| 1 | 135 | Spanish-language comic strips and single panels with speech bubbles |
| 6 | 620 | Full multi-panel comic pages and Sunday supplements |
| 7 | 132 | Political editorial cartoons (elections, Congress); many labelled "Map" by the detector |
| 8 | 396 | Single-panel gag cartoons and short strips ("From Nine to Five", "Tan Topics", "Pogo") |
| 16 | 109 | Children's colouring pictures ("Junior Editors") and serial-story line art |
| **Portraits** | | |
| 2 | 990 | Head-and-shoulders portraits of individual men with name captions |
| 9 | 334 | Portraits cropped together with headline or article text; multi-portrait groups |
| 20 | 395 | Head-and-shoulders portraits of individual women |
| **Press photos** | | |
| 11 | 1,646 | Group and event photos: meetings, handshakes, clubs, award ceremonies |
| 12 | 163 | Sports, mostly baseball, also boxing and football |
| 14 | 554 | News photos of scenes and objects: buildings, aircraft, ships, accidents, crowds |
| 21 | 317 | Full-figure photos of women and fashion photos ("La Moda al Día"), actresses |
| **Advertising** | | |
| 10 | 623 | Department-store fashion ads with drawn garments and prices |
| 13 | 175 | Real estate: single-family houses and housing developments around Washington |
| 15 | 366 | Furniture, household and appliance ads, multi-item sale ads |
| 17 | 333 | Food, drink and cosmetics ads, recipe photos |
| 18 | 211 | Isolated product images (fridge, TV, hat, shoes, furniture) |
| 19 | 178 | Narrow single-figure fashion drawings (dresses, corsets, suits) |
| **Layout elements** | | |
| 3 | 110 | Recurring section mastheads of the Spanish-language paper ("Buzón Sentimental", "Hemisferio") and repeated travel ads |
| 4 | 105 | Weather maps, location sketches and recurring illustrated features |
| 5 | 159 | Column mastheads and banners of English-language papers ("Outdoors", "Washington See Saw", store banners) |
| **Noise** | | |
| -1 | 1,429 | Mixed: jumble puzzles, wedding photos, charts, single ads, animals |

Observations:

- Without any subclustering, CLIP already separates several groups that the
  ResNet-18 taxonomy only reached after refining clusters 2 and 5: food,
  products, buildings, group photographs and portraits.
- Many images that the detector mislabelled are grouped correctly by content,
  e.g. political cartoons labelled "Map" (cluster 7) and crosswords labelled
  "Comics/Cartoon" (cluster 0).
- Clusters 3 and 5 (and partly 4) consist of recurring page furniture rather
  than editorial images. Because the same masthead appears in every issue,
  these clusters would look highly "circulated"; they should likely be
  excluded or treated separately in the circulation analysis.

## Outputs

`dataset/embeddings_clip/`

- `embeddings_clip.npy`: 9,604 × 512 CLIP embeddings
- `embeddings_clip_meta.csv`: metadata in the same row order
- `metadata_all.json`: merged per-page metadata

`dataset/clustering/clip_pca50_umap30_hdbscan/`

- `clustered_embeddings.csv`, `cluster_labels.npy`: cluster per image, with
  membership probability and outlier score
- `cluster_sizes.csv`, `cluster_category_composition.csv`
- `pca_reduced.npy`, `umap_reduced.npy`
- `experiment_config.json`
- `clustering_evaluation_metrics.csv`, `evaluation_category_cluster_table.csv`
- `resnet_vs_clip_metrics.csv`
- `cluster_descriptions.csv`: one row per taxonomy category with its primary
  category, included clusters, description, image count and dominant detector
  category
- `contact_sheets_sample/`: one sheet per cluster plus `noise.jpg`
- `final_visual_taxonomy.csv`: taxonomy per image (`original_cluster`,
  `primary_visual_category`, `visual_category`, ...)
- `taxonomy_coverage.csv`
- `final_taxonomy_contact_sheets/`: every image of each visual category,
  100 per sheet (88 sheets, 8,175 images, none missing), with
  `contact_sheet_index.csv`; plus 15 sheets with all 1,429 unassigned images
  (`unassigned_original_noise_*.jpg`, `contact_sheet_index_unassigned.csv`)

## Not Done

- Subclustering of CLIP clusters: not needed for a taxonomy of this size; the
  largest category (group, event and sports photographs, 1,809 images) would
  be the first candidate.
- HDBSCAN parameter comparison (`experiments/compare_hdbscan.py`) and stability
  experiments for CLIP.
- Full contact sheets per baseline cluster (only per taxonomy category).

## Running the Scripts

Run commands from the `data/` directory, as for the ResNet-18 scripts.

```bash
python3 clustering/evaluation/evaluate_clustering_clip.py
python3 clustering/evaluation/compare_resnet_clip.py
python3 clustering/visualization/generate_sample_contact_sheets_clip.py
python3 clustering/pipeline/create_final_taxonomy_clip.py
python3 clustering/evaluation/evaluate_final_taxonomy_clip.py
python3 clustering/visualization/generate_final_taxonomy_contact_sheets_clip.py
python3 clustering/visualization/generate_final_taxonomy_contact_sheets_clip.py --unassigned
```

`generate_final_taxonomy_contact_sheets_clip.py` differs from the ResNet-18
version in one respect: it loads the 100 images of a sheet in parallel and, on
macOS, makes OneDrive files cloud-only again after each sheet. Loading the
images one by one from OneDrive would take several hours, and keeping all of
them downloaded needs about 11 GB of disk space.

Required packages: `torch`, `torchvision`, `transformers`, `umap-learn`,
`hdbscan`, `scikit-learn`, `pandas`, `numpy`, `pillow`.
