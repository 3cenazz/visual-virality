"""
Identify repeated newspaper images via pixel similarity or embeddings.

Input metadata must contain an image_path column. The embeddings method expects
one embedding row per metadata row, in exactly the same order.

Both methods use connected components: if A matches B and B matches C, all
three receive the same image_id. This is useful for imperfect scans, but can
also create transitive false matches; inspect borderline clusters manually.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm
import time


def _load_standardized_pixels(path, size=(224, 224)):
    """Load RGB pixels, preserving aspect ratio by padding to a fixed canvas."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.pad(im, size, method=Image.Resampling.LANCZOS, color=(255, 255, 255))
        return np.asarray(im, dtype=np.uint8)

def _load_standardized_pixels_retry(path, size=(224,224), max_retries=3):
    for attempt in range(1, max_retries+1):
        try:
            return _load_standardized_pixels(path, size)
        except(TimeoutError, OSError) as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Could not load image after {max_retries} attempts: "
                    f"{path}\nOriginal error: {e}"
                ) from e
            wait = 2 ** attempt
            tqdm.write(
                f"Image read failed (attempt {attempt}/{max_retries}). "
                f"Retrying in {wait}s: {path}"
            )
            time.sleep(wait)


def pixel_similarity(image_a, image_b, size=(224, 224)):
    """
    Return normalised pixel similarity in [0, 1].
    1 means identical standardised pixels. Sensitive to shifts, crop changes,
    contrast changes and scan/compression artefacts.
    """
    a = _load_standardized_pixels(image_a, size).astype(np.float32)
    b = _load_standardized_pixels(image_b, size).astype(np.float32)
    return float(1.0 - np.mean(np.abs(a - b)) / 255.0)


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _stable_cluster_ids(uf, paths, prefix):
    roots = [uf.find(i) for i in range(len(paths))]
    root_to_id = {}
    for i, root in enumerate(roots):
        if root not in root_to_id:
            digest = hashlib.sha1(str(paths[i]).encode("utf-8")).hexdigest()[:12]
            root_to_id[root] = f"{prefix}_{digest}"
    return [root_to_id[root] for root in roots]


def identify_repeated_images_pixel(
    metadata,
    image_path_col="image_path",
    threshold=0.95,
    size=(224, 224),
):
    """
    Pairwise pixel comparison. O(N^2) comparisons; best for small/medium sets.
    Returns a copy of metadata with pixel_image_id.
    """
    if image_path_col not in metadata:
        raise ValueError(f"Missing metadata column: {image_path_col}")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    df = metadata.copy().reset_index(drop=True)
    paths = df[image_path_col].astype(str).tolist()

    pixels = []
    for path in tqdm(
        paths,
        desc="Loading images for pixel matching",
        unit="image"
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        image = _load_standardized_pixels_retry(path, size=size, max_retries=3)
        pixels.append(image.astype(np.int16))

    uf = _UnionFind(len(df))
    matched_pairs = []

    total_comparisons = len(df) * (len(df) - 1) // 2
    with tqdm(
        total=total_comparisons, 
        desc="Comparing pixel similarity",
        unit="pair") as pbar:
        for i in range(len(df)):
            for j in range(i + 1, len(df)):
                score = 1.0 - np.mean(np.abs(pixels[i] - pixels[j])) / 255.0
                if score >= threshold:
                    uf.union(i, j)
                    matched_pairs.append((i, j, float(score)))
                pbar.update(1)

    df["pixel_image_id"] = _stable_cluster_ids(uf, paths, "pix")
    df = df.drop(columns=["image_path"], errors="ignore")
    
    return df, pd.DataFrame(
        matched_pairs, columns=["row_i", "row_j", "pixel_similarity"]
    )


def identify_repeated_images_embeddings(
    metadata,
    embeddings,
    threshold=0.95,
    image_id_col="embedding_image_id",
    candidate_neighbours=30,
):
    """
    Embedding cosine similarity fallback.
    Uses nearest-neighbour candidate generation, then thresholding.
    candidate_neighbours controls how many possible matches are checked per image.
    """
    if len(metadata) != len(embeddings):
        raise ValueError("metadata and embeddings must have equal row counts")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    df = metadata.copy().reset_index(drop=True)
    x = normalize(np.asarray(embeddings, dtype=np.float32))
    n = len(df)

    if n == 0:
        df[image_id_col] = []
        return df, pd.DataFrame(columns=["row_i", "row_j", "cosine_similarity"])

    k = min(max(2, candidate_neighbours + 1), n)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    nn.fit(x)
    distances, indices = nn.kneighbors(x)

    uf = _UnionFind(n)
    matched_pairs = set()
    
    for i in tqdm(
        range(n),
        desc="Comparing embedding similarity",
        unit="image"):
        for distance, j in zip(distances[i], indices[i]):
            j = int(j)
            if i == j:
                continue
            similarity = 1.0 - float(distance)
            if similarity >= threshold:
                pair = (min(i, j), max(i, j))
                if pair not in matched_pairs:
                    matched_pairs.add(pair)
                    uf.union(i, j)

    paths = (
        df["image_path"].astype(str).tolist()
        if "image_path" in df
        else [str(i) for i in range(n)]
    )
    df[image_id_col] = _stable_cluster_ids(uf, paths, "emb")
    df = df.drop(columns=["image_path"], errors="ignore")

    pairs = []
    for i, j in sorted(matched_pairs):
        pairs.append((i, j, float(np.dot(x[i], x[j]))))

    return df, pd.DataFrame(
        pairs, columns=["row_i", "row_j", "cosine_similarity"]
    )
