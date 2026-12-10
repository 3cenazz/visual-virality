# Visual Virality

Do visually surprising images circulate more widely? This project measures the **visual surprisal** of images in 1956 U.S. newspapers and relates it to how often each image is reprinted across issues (**circulation**).

Data: page scans from the Library of Congress's [Chronicling America](https://www.loc.gov/collections/chronicling-america/) collection, with images detected by [Newspaper Navigator](https://news-navigator.labs.loc.gov/).

| | |
|---|---|
| Period | 5 Jan – 29 Dec 1956 |
| Newspaper pages | 5,695 |
| Detected image crops | 52,002 (incl. advertisements) |
| Crops analysed (advertisements excluded) | 9,604 |
| Publishers | 14 (Evening Star: 65 % of crops) |
| Visual categories (CLIP taxonomy) | 14 |

## Pipeline

```
1. Data extraction      data/              page scans → image crops + metadata
2. Embeddings           data/clustering/   CLIP ViT-B/32, 512-d, L2-normalised
3. Visual taxonomy      data/clustering/   PCA → UMAP → HDBSCAN → 14 visual categories
4. Surprisal            analysis/          running distribution over past images
5. Image repetition     analysis/          group reprints of the same image (image_id)
6. Circulation          analysis/          number of distinct issues per image
7. Regression           analysis/          circulation ~ surprisal + controls
```

Steps 1–3 are documented in [`data/README.md`](data/README.md), [`data/clustering/README.md`](data/clustering/README.md) and [`data/clustering/README_clip.md`](data/clustering/README_clip.md). Steps 4–7 are described below.

## Setup

```bash
python -m pip install -r analysis/requirements.txt
```

The dataset is not in this repository; it lives in the shared OneDrive folder. The code reads it from `../dataset`, a folder next to the repository (set in [`analysis/config.py`](analysis/config.py)). Link your synced copy there:

```bash
ln -s "$HOME/Library/CloudStorage/OneDrive-epfl.ch/Dateien von Ecenaz Egri - dataset" ../dataset
```

## 4. Surprisal

[`analysis/running_dist.py`](analysis/running_dist.py), run with [`analysis/run_surprisal_pipeline.py`](analysis/run_surprisal_pipeline.py)

For every image, in chronological order, the reference set is all images published in the preceding window of 3, 7 or 30 days. Images from the same day are excluded, as there is no order within a day. Each score compares the image's CLIP embedding with this reference set:

| Score | Question it answers | High value means |
|---|---|---|
| `kde_full_{w}` | How close is the nearest similar image? Kernel density over cosine distances (bandwidth 0.05), surprisal = −log(density) | nothing similar was published recently |
| `kde_knn10_{w}`, `kde_knn1_{w}` | Same, using only the 10 or the single nearest neighbours | |
| `softmax_full_{w}` | Do any past images stand out as similar? Entropy of a softmax (temperature 0.1) over cosine similarities | no image stands out |
| `cosine_*` | Mean cosine distance to all / the 10 nearest / the nearest image | |

Scores are computed over all images (`all`), within the same visual category (`category`) or within the same publisher (`publisher`). Images with fewer than 5 reference images get no score.

```bash
python -m analysis.run_surprisal_pipeline
```

Output: `dataset/surprisal/running_dist_{all,category,publisher}_{clip,resnet18}.csv`, one row per image.

**Reading the scores.**
- `kde_full` is the most direct novelty measure; it tracks the distance to the nearest neighbour (Spearman ρ = 0.85).
- `softmax_full` grows with the number of images in the window (ρ = 0.93 with `history_count`). It is therefore not comparable across busy and quiet periods.
- A reprint finds its own earlier copy in the window, so its surprisal reflects "printed recently" more than its visual context.

## 5–7. Image repetition, circulation and regression

[`analysis/run_circulation_pipeline.py`](analysis/run_circulation_pipeline.py)

**Image repetition** ([`image_repetition.py`](analysis/image_repetition.py)) assigns the same `image_id` to reprints of one image, by pixel similarity (`--rep pixel`) or CLIP cosine similarity (`--rep embed`), both with threshold 0.95. Matches are joined transitively (if A matches B and B matches C, all three share one ID), so borderline groups should be checked by eye.

**Circulation** ([`circulation.py`](analysis/circulation.py)) is `issue_circulation = log(issue_count / mean issue_count)`, where `issue_count` is the number of distinct issues (publisher × date) containing the image. Alternatives: `--circ publisher` and `--circ time`.

**Regression** ([`circulation_reg.py`](analysis/circulation_reg.py)) uses one row per `image_id` and takes the surprisal of its **first appearance**, i.e. how novel the image was when it entered the corpus. Averaging over all appearances (`--regression-aggregation mean`) would bias the results, because later reprints lower the surprisal score of frequently reprinted images. For each surprisal column the script reports a Pearson correlation and an OLS regression with HC3 robust standard errors.

Control variables (default), taken from the first appearance:

| Control | Definition |
|---|---|
| `visual_category` | CLIP taxonomy, 14 categories |
| `log_area` | log of the crop's bounding-box area |
| `front_page` | 1 if on page 1 |
| `y_position` | vertical centre of the crop relative to page height (0 = top, 1 = bottom); page height estimated per publisher from crop coordinates |
| `publisher_grouped` | publisher; those with < 30 crops merged into "Other" |
| `month` | publication month |

```bash
# Repetition, circulation and regression in one run
python -m analysis.run_circulation_pipeline --rep embed --circ issue --circreg

# Reuse existing image IDs
python -m analysis.run_circulation_pipeline --circ issue --circreg \
    --image-ids ../dataset/circulation/repetition_embed.csv

# Leave out recurring formats (crosswords, headers/banners/maps, comic strips)
python -m analysis.run_circulation_pipeline --circ issue --circreg \
    --image-ids ../dataset/circulation/repetition_embed.csv --exclude-recurring-formats
```

Useful flags: `--surprisal-level {all,category,publisher}`, `--surprisal-cols`, `--control-cols` (pass with no values to run without controls), `--exclude-categories`, and `--start-date`, `--end-date`, `--category`, `--publisher` to restrict the images.

Output in `dataset/circulation/`: `circulation_regression_summaries.txt` (full model output), `circulation_correlations.csv` (Pearson), `circulation_regression_data.csv` (image-level data), `circulation_issue.csv`.

## Results

Embedding-based repetition, issue circulation, surprisal over all images (`all`), CLIP. Full output: `dataset/circulation/regression_with_controls/` in the shared folder.

**Image repetition.** Of 8,638 distinct images, 332 (3.8 %) appear in more than one issue; 155 of these appear on different days. The most reprinted image IDs are recurring material (a comic strip, two male portraits mostly on page 4, a crossword, headers), not one-off news images.

**Surprisal and circulation** (OLS with all six controls; b = change in `issue_circulation` per unit of surprisal):

| Surprisal | All categories: b [95 % CI] | p | Without recurring formats: b [95 % CI] | p |
|---|---|---|---|---|
| `kde_full_3d` | −0.004 [−0.008, 0.001] | 0.15 | −0.001 [−0.005, 0.003] | 0.61 |
| `kde_full_7d` | −0.005 [−0.010, 0.000] | 0.08 | −0.002 [−0.006, 0.002] | 0.33 |
| `kde_full_30d` | −0.005 [−0.010, −0.000] | 0.04 | −0.002 [−0.006, 0.003] | 0.41 |
| `softmax_full_3d` | −0.018 [−0.030, −0.005] | 0.008 | −0.019 [−0.031, −0.006] | 0.003 |
| `softmax_full_7d` | −0.019 [−0.032, −0.007] | 0.003 | −0.018 [−0.030, −0.005] | 0.006 |
| `softmax_full_30d` | −0.014 [−0.026, −0.003] | 0.02 | −0.015 [−0.026, −0.004] | 0.006 |
| R² | 0.061–0.065 | | 0.028–0.034 | |

**Summary.** In our 1956 corpus, visual surprisal is not positively associated with image circulation. Whether an image appears in multiple issues depends mainly on its visual category: recurring formats such as crosswords and headers account for most of the image repetition. KDE surprisal shows at most a weak negative association, which disappears once recurring formats are excluded and visual category, image size, page position, publisher and publication month are controlled for. An entropy-based surprisal measure (`softmax_full`) retains a small negative effect, which becomes stronger with controls.

Other findings:
- Visual category explains most of the model's R²: crosswords appear in about 70 % more issues than the reference category, headers/banners/maps in about 12 % more.
- Larger images are reprinted slightly less often (p < 0.001). Page position, front page and publisher show no effect. Horizontal page position was tested as a robustness check and changed nothing (p > 0.2).

## Limitations

- **Little variation in the outcome.** 96 % of images appear only once, so OLS on `issue_circulation` is a rough fit. A logistic model (reprinted yes/no) would be a natural robustness check.
- **Censoring at year end.** Images first published late in 1956 have less time to be reprinted; `month` is included as a control for this reason.
- **Publisher attribution.** 43 % of crops have an ambiguous publisher match (`publisher_match_status = ambiguous`), which affects the publisher and page-position controls.
- **Repetition quality.** Transitive matching can merge similar but different images, especially comic strips. A manual check of the ten most reprinted image IDs is in `dataset/circulation/reptest_image_check/`.
- **`softmax_full` depends on the number of images in the window.** Its effect persists when `log(history_count)` is added as a control, but its size should not be read literally.

## Repository structure

```
analysis/                 surprisal, repetition, circulation, regression
  config.py               dataset paths
  running_dist.py         surprisal scores (running distribution)
  run_surprisal_pipeline.py
  image_repetition.py     pixel / embedding matching
  circulation.py          issue, publisher and temporal circulation
  circulation_reg.py      correlation, regression, control variables
  run_circulation_pipeline.py
  run_temporal_cv.py      checks kNN scores against the full-history score
data/
  data_extraction_codes/, src/   download, detection and cropping
  clustering/             embeddings, clustering, visual taxonomy, contact sheets
```
