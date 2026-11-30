# Image Clustering

This directory contains the scripts used to extract visual embeddings, perform
unsupervised image clustering, refine selected clusters, and evaluate the
resulting visual taxonomy for the Visual Virality project.

The same baseline clustering with CLIP embeddings is described in
[`README_clip.md`](README_clip.md).

## Directory Structure

- `pipeline/`: Main embedding, clustering, subclustering, and taxonomy scripts.
- `evaluation/`: Internal and external clustering evaluation.
- `experiments/`: Parameter comparisons and subcluster stability experiments.
- `visualization/`: Contact sheet generation for visual inspection.

Generated datasets, embeddings, clustering labels, and experiment outputs are
stored separately under `data/dataset/`.

## Methodology

### 1. Image Embeddings

- Model: ResNet18
- Embedding dimensionality: 512

Script: `pipeline/compute_embeddings.py`

### 2. Dimensionality Reduction

- PCA: 512 to 50 dimensions
- UMAP: 10 dimensions
- UMAP `n_neighbors`: 30

### 3. Initial Clustering

- Algorithm: HDBSCAN
- `min_cluster_size`: 100
- `min_samples`: 5

Script: `pipeline/cluster_embeddings.py`

The initial clustering produced eight visual clusters and a noise group.

### 4. Subclustering

Two original clusters were selected for further refinement:

- Original cluster 5: HDBSCAN with `min_cluster_size=100` and
  `min_samples=5`, producing six subclusters.
- Original cluster 2: HDBSCAN with `min_cluster_size=20` and
  `min_samples=3`, producing two subclusters.

Scripts:
- `pipeline/subcluster_cluster5.py`
- `pipeline/subcluster_cluster2.py`

### 5. Final Visual Taxonomy

The refined labels are combined into a detailed visual taxonomy.

Scripts:
- `pipeline/create_final_taxonomy.py`
- `pipeline/add_primary_categories.py`

The resulting taxonomy contains 14 detailed visual categories. Images not
assigned to a subcluster retain their original parent category where possible.

## Evaluation

The evaluation scripts cover:

- External clustering metrics, including homogeneity, completeness,
  V-measure, and adjusted Rand index.
- Internal metrics, including silhouette score, Davies-Bouldin index,
  and Calinski-Harabasz index.
- Comparison of clustering configurations.
- Fair comparison between the original and refined taxonomies on the same
  image population.
- Parent-cluster subclustering evaluation.

See `evaluation/` for the corresponding scripts.

## Experiments and Visualization

The `experiments/` directory contains scripts for comparing HDBSCAN
configurations and assessing subcluster stability.

The `visualization/` directory contains scripts for generating contact sheets
used for manual inspection and interpretation of visual clusters.

### Quantitative Evaluation of the Visual Taxonomy

The initial HDBSCAN clustering identified eight clusters, excluding noise, and assigned 8,558 of the 9,604 images (89.11%). To investigate whether hierarchical subclustering improved the visual organization of the dataset, we evaluated the resulting detailed taxonomy using Silhouette Score, Davies–Bouldin Index, and Calinski–Harabasz Index.

The final taxonomy contained 14 visual categories and assigned 7,167 images (74.63%) to a category. Since the additional subclustering stage introduced further unassigned images, we conducted a controlled comparison using the same 7,167 images for both the original and detailed taxonomies.

On this shared population, the Silhouette Score increased from 0.3752 for the original eight-cluster solution to 0.5098 for the 14-category taxonomy. The Calinski–Harabasz Index also increased from 6,964.22 to 17,670.35, while the Davies–Bouldin Index remained nearly unchanged (0.5851 and 0.5865, respectively).

These results suggest that the hierarchical subdivision improved the geometric separation of the resulting visual categories in the UMAP embedding space. However, the metrics do not independently establish semantic coherence, and the increase in the number of categories should be considered when interpreting the results. Therefore, quantitative evaluation was complemented by visual inspection of cluster samples and assessment of category consistency.

The final taxonomy provides a more fine-grained organization of the newspaper images, while retaining unassigned images rather than forcing ambiguous samples into potentially unsuitable categories.

### Evaluation of Hierarchical Subclustering

To investigate the effectiveness of hierarchical refinement, the two selected parent clusters (Clusters 2 and 5) were evaluated separately using Silhouette Score, Davies–Bouldin Index, and Calinski–Harabasz Index.

**Cluster 2** contained 278 images and was subdivided into two visual categories, with 255 images retained (91.73% coverage). The resulting subclusters achieved a Silhouette Score of 0.6609 and a Davies–Bouldin Index of 0.4482, indicating strong geometric separation. Visual inspection identified the two groups as portrait grids and multi-portrait strips, and portrait-based editorial article layouts.

**Cluster 5**, containing 4,778 images, was subdivided into six categories. A total of 3,410 images were assigned to these categories (71.37% coverage), while 1,368 images remained unassigned at the secondary clustering level. The resulting taxonomy achieved a Silhouette Score of 0.4440 and a Davies–Bouldin Index of 0.6991. The identified categories included food and tableware, retail products and household appliances, buildings and architecture, landscapes and outdoor views, group and social photographs, and individual and two-person portraits.

The results indicate that the effectiveness of hierarchical refinement varies across parent clusters. Cluster 2 exhibited particularly strong separation between its two layout-based categories, whereas Cluster 5 revealed a broader range of photographic categories with comparatively less distinct boundaries. This difference reflects the varying visual heterogeneity of the original clusters and demonstrates the value of evaluating hierarchical subdivisions individually.

All internal metrics were calculated in the 10-dimensional UMAP embedding space and were complemented by visual inspection of the resulting clusters.

## Running the Scripts

Run commands from the `data/` directory.

For example:

```bash
python3 clustering/pipeline/cluster_embeddings.py
python3 clustering/evaluation/evaluate_final_taxonomy.py
