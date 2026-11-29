# Image Clustering

This directory contains the scripts used to extract visual embeddings, perform
unsupervised image clustering, refine selected clusters, and evaluate the
resulting visual taxonomy for the Visual Virality project.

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

## Running the Scripts

Run commands from the `data/` directory.

For example:

```bash
python3 clustering/pipeline/cluster_embeddings.py
python3 clustering/evaluation/evaluate_final_taxonomy.py